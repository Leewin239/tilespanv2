"""Bounded, typed synthesis of output-region compute/communication programs.

This version lowers the sum-to-row-owner contract. It constructs instruction
sequences and emits new TileLang source, rather than selecting a kernel
factory variant. Atom contracts and the grammar remain human supplied.
The verifier checks the abstract program; it is not a proof of the GPU
compiler, floating-point arithmetic, or the entire device memory model.
"""

from dataclasses import asdict, dataclass
from hashlib import sha256
import importlib.util
import json
from math import ceil
from pathlib import Path
import sys


@dataclass(frozen=True)
class Instruction:
    kind: str
    regions: tuple[int, ...] = ()
    slot: int = -1


@dataclass(frozen=True)
class TileProgram:
    tile_rows: int
    segment_rows: int
    columns: int
    tile_k: int
    threads: int
    stages: int
    slots: int
    instructions: tuple[Instruction, ...]
    partition_axis: str = "rows"

    @property
    def key(self):
        data = asdict(self)
        if self.partition_axis == "rows":
            data.pop("partition_axis")  # Preserve v1 row-program identities.
        return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]

    @classmethod
    def from_dict(cls, value):
        data = dict(value)
        data["instructions"] = tuple(Instruction(item["kind"], tuple(item.get("regions", ())),
                                                   item.get("slot", -1)) for item in data["instructions"])
        return cls(**data)


@dataclass(frozen=True)
class Contract:
    rows: int = 4096
    columns: int = 2048
    reduction: int = 6144
    ranks: int = 2
    grid_ctas: int = 132
    meaning: str = "sum_to_row_owner"


def compute_groups(program):
    return tuple(item.regions for item in program.instructions if item.kind == "compute")


def memory_bytes(program):
    groups = compute_groups(program)
    live = max(map(len, groups), default=0)
    height, width = region_shape(program)
    inputs = ((live * height + width) if program.partition_axis == "rows" else (height + live * width)) * program.tile_k * 2
    outputs = program.slots * height * width * 2
    return program.stages * inputs + outputs


def region_shape(program):
    # segment_rows is the v1 serialized partition extent; column partitioning
    # interprets that extent along N while retaining file compatibility.
    return ((program.segment_rows, program.columns) if program.partition_axis == "rows"
            else (program.tile_rows, program.segment_rows))


def region_count(program):
    axis_extent = program.tile_rows if program.partition_axis == "rows" else program.columns
    return axis_extent // program.segment_rows


def verify(program, contract, shared_limit=232448):
    """Check coverage, register liveness, async reads and full completion.

    Check two loop iterations and an explicit epilogue drain, so a program
    cannot pass by assuming output slots are empty at every tile boundary.
    Wait-read frees shared storage; only wait-complete establishes the
    external result's visibility. Backend atoms contain the CTA joins.
    """
    if contract.meaning != "sum_to_row_owner":
        raise ValueError("unsupported collective contract")
    ints = (program.tile_rows, program.segment_rows, program.columns, program.tile_k,
            program.threads, program.stages, program.slots, contract.rows,
            contract.columns, contract.reduction, contract.ranks, contract.grid_ctas)
    if any(type(value) is not int or value <= 0 for value in ints):
        raise ValueError("positive integer geometry required")
    if contract.ranks < 2 or contract.reduction % contract.ranks:
        raise ValueError("invalid equal K partition")
    if contract.rows % (contract.ranks * program.tile_rows) or contract.columns % program.columns:
        raise ValueError("parent tiles must fit owner row shards")
    if (contract.reduction // contract.ranks) % program.tile_k:
        raise ValueError("K coverage is not exact")
    if program.partition_axis not in ("rows", "columns"):
        raise ValueError("unknown rectangular partition axis")
    axis_extent = program.tile_rows if program.partition_axis == "rows" else program.columns
    if axis_extent % program.segment_rows or program.segment_rows not in (64, 128):
        raise ValueError("unsupported exact rectangular partition")
    if program.columns not in (128, 256) or program.tile_k != 64:
        raise ValueError("unsupported MMA/TMA shape")
    if program.threads not in (128, 256) or program.slots not in (1, 2) or not 2 <= program.stages <= 4:
        raise ValueError("unsupported resource configuration")
    groups = compute_groups(program)
    if not groups or memory_bytes(program) > shared_limit:
        raise ValueError("shared-memory capacity exceeded")
    if len({len(group) for group in groups}) != 1:
        raise ValueError("backend currently folds only equal-sized compute groups")
    height, width = region_shape(program)
    accumulator_registers = max(map(len, groups)) * height * width // program.threads
    if accumulator_registers > 128:
        raise ValueError("accumulator live range exceeds conservative register budget")
    if {item.slot for item in program.instructions if item.kind == "stage"} != set(range(program.slots)):
        raise ValueError("unused shared slots must be eliminated before synthesis screening")
    regions = set(range(region_count(program)))
    pending_reads, pending_writes, staged = set(), set(), {}
    read_waits = complete_waits = 0
    for iteration in range(2):
        computed, live, stores = set(), set(), set()
        for index, item in enumerate(program.instructions):
            if item.kind == "compute":
                if item.slot != -1 or not item.regions or len(set(item.regions)) != len(item.regions):
                    raise ValueError("invalid compute instruction")
                if live or set(item.regions) & computed or not set(item.regions) <= regions:
                    raise ValueError("accumulator overwrite or duplicate/unbounded compute")
                computed.update(item.regions)
                live.update(item.regions)
            elif item.kind == "stage":
                if len(item.regions) != 1 or not 0 <= item.slot < program.slots:
                    raise ValueError("invalid stage instruction")
                region = item.regions[0]
                if region not in live or item.slot in pending_reads or item.slot in staged:
                    raise ValueError("read-before-produce or shared output reused before TMA read completion")
                live.remove(region)
                staged[item.slot] = (iteration, region)
            elif item.kind == "store":
                if len(item.regions) != 1 or not 0 <= item.slot < program.slots:
                    raise ValueError("invalid store instruction")
                region = item.regions[0]
                if staged.get(item.slot) != (iteration, region) or region in stores:
                    raise ValueError("store does not match staging or duplicates an output")
                del staged[item.slot]
                stores.add(region)
                pending_reads.add(item.slot)
                pending_writes.add((iteration, index, region))
            elif item.kind in ("wait_read", "wait_complete"):
                if item.regions or item.slot != -1:
                    raise ValueError("wait applies to the issuing thread's complete store group")
                pending_reads.clear()
                if item.kind == "wait_complete":
                    complete_waits += 1
                    pending_writes.clear()
                else:
                    read_waits += 1
            else:
                raise ValueError("unknown instruction")
        if computed != regions or stores != regions or live or staged:
            raise ValueError("incomplete output coverage or live accumulators at tile boundary")
    # The emitter adds one unconditional complete wait after the outer tile
    # loop. This is part of the IR contract, not an inferred read-only wait.
    pending_reads.clear()
    pending_writes.clear()
    return {"checked_iterations": 2, "segments": len(regions), "compute_groups": groups,
            "mma_accumulator_registers_per_thread": accumulator_registers,
            "estimated_shared_bytes": memory_bytes(program),
            "read_waits_per_iteration": read_waits // 2,
            "complete_waits_per_iteration": complete_waits // 2,
            "function_exit_requires_complete_drain": True,
            "partition_axis": program.partition_axis, "region_shape": (height, width),
            "output_coverage": "each parent-tile rectangular region computed and stored exactly once per rank",
            "assumptions": "trusted full-K MMA, shared staging with proxy fence, TMA store-add, issuer wait and CTA join atoms"}


def compositions(total, maximum):
    if not total:
        yield ()
    for first in range(1, min(maximum, total) + 1):
        for rest in compositions(total - first, maximum):
            yield (first,) + rest


def assemble(tile_rows, segment_rows, columns, threads, slots, groups, eager, partition_axis="rows"):
    """Construct a legal word in the compute/stage/store/wait grammar."""
    instructions, region, issued = [], 0, 0
    busy = set(range(slots))  # Conservative loop-entry state, including wraparound.
    for size in groups:
        current = tuple(range(region, region + size))
        instructions.append(Instruction("compute", current))
        for part in current:
            slot = issued % slots
            # The loop repeats, so even a slot's first static use can still
            # have an in-flight read from the preceding parent tile.
            if slot in busy:
                instructions.append(Instruction("wait_read"))
                busy.clear()
            instructions.append(Instruction("stage", (part,), slot))
            instructions.append(Instruction("store", (part,), slot))
            busy.add(slot)
            if eager:
                instructions.append(Instruction("wait_complete"))
                busy.clear()
            issued += 1
        region += size
    height, width = (segment_rows, columns) if partition_axis == "rows" else (tile_rows, segment_rows)
    input_bytes = ((max(groups) * height + width) if partition_axis == "rows" else (height + max(groups) * width)) * 64 * 2
    output_bytes = slots * height * width * 2
    stages = min(4, (232448 - output_bytes) // input_bytes)
    return TileProgram(tile_rows, segment_rows, columns, 64, threads, stages, slots, tuple(instructions), partition_axis)


def estimate(program, contract):
    """Uncalibrated structural screen; measured full calls decide winners."""
    groups = compute_groups(program)
    k = contract.reduction // contract.ranks
    waves = ceil((contract.rows // program.tile_rows) * (contract.columns // program.columns) / contract.grid_ctas)
    compute = 2 * program.tile_rows * program.columns * k / (650e6 / 132)
    loaded_extent = ((program.tile_rows + len(groups) * program.columns) if program.partition_axis == "rows"
                     else (len(groups) * program.tile_rows + program.columns))
    loads = k * loaded_extent * 2 / (10e6 / 132)
    startup = len(groups) * program.stages * 0.15
    stores = region_count(program)
    blocking = sum(i.kind == "wait_complete" for i in program.instructions)
    return waves * (max(compute, loads) + startup + 0.45 * stores + 0.9 * blocking)


def synthesize(contract, limit=6):
    candidates, rejected = {}, 0
    for parent in (128, 256):
        for segment in (64, 128):
            for columns in (128, 256):
                for axis in ("rows", "columns"):
                    if axis == "columns" and segment >= columns:
                        continue  # Same whole-tile region already has a row representation.
                    for threads in (128, 256):
                        height, width = (segment, columns) if axis == "rows" else (parent, segment)
                        parts = (parent if axis == "rows" else columns) // segment
                        maximum = min(parts, 128 * threads // (height * width))
                        for grouping in compositions(parts, maximum):
                            for slots in (1, 2):
                                for eager in (False, True):
                                    if eager and slots == 2:
                                        continue  # Dominated: every store drains before another slot can help.
                                    program = assemble(parent, segment, columns, threads, slots, grouping, eager, axis)
                                    try:
                                        certificate = verify(program, contract)
                                    except ValueError:
                                        rejected += 1
                                        continue
                                    candidates[program.key] = (program, certificate, estimate(program, contract))
    ranked = sorted(candidates.values(), key=lambda entry: (entry[2], entry[0].key))
    chosen, skeletons = [], set()
    for entry in ranked:
        program = entry[0]
        skeleton = (program.partition_axis, compute_groups(program), program.segment_rows,
                    any(i.kind == "wait_complete" for i in program.instructions))
        if skeleton not in skeletons:
            chosen.append(entry)
            skeletons.add(skeleton)
        if len(chosen) >= limit:
            break
    return chosen, {"legal_programs": len(candidates), "rejected_by_contract": rejected,
                    "measurement_budget": limit, "selection": "cost rank with compute/communication skeleton diversity",
                    "novelty_scope": "generated instruction sequences within a human-defined grammar; no claim of academic novelty"}


def emit_source(program, contract):
    verify(program, contract)
    m, n, sr, bk = program.tile_rows, program.columns, program.segment_rows, program.tile_k
    groups = compute_groups(program)
    live = max(map(len, groups))
    local_m, local_k = contract.rows // contract.ranks, contract.reduction // contract.ranks
    row_tiles, col_tiles = contract.rows // m, contract.columns // n
    total_tiles = row_tiles * col_tiles
    lines = ["# Generated from verified tile-program IR. See third_party/LICENSE.TileScale.",
             "import tilelang", "import tilelang.language as T", "", "@tilelang.jit(compile_once=True)",
             "def build():", "    @T.prim_func", "    def main(",
             f"        A: T.Tensor(({contract.rows}, {local_k}), T.bfloat16),",
             f"        B: T.Tensor(({local_k}, {contract.columns}), T.bfloat16),",
             f"        C: T.Tensor(({local_m}, {contract.columns}), T.bfloat16),", "    ):",
             f"        with T.Kernel({contract.grid_ctas}, threads={program.threads}) as bid:",
             "            rank = T.get_rank()", "            with T.sm_specialize_scope(auto_ws=True):"]
    height, width = region_shape(program)
    if program.partition_axis == "rows":
        lines.append(f"                b = T.alloc_shared(({bk}, {n}), T.bfloat16)")
    else:
        lines.append(f"                a = T.alloc_shared(({m}, {bk}), T.bfloat16)")
    lines.append(f"                out = T.alloc_shared(({program.slots}, {height}, {width}), T.bfloat16)")
    for position in range(live):
        operand = (f"a{position} = T.alloc_shared(({sr}, {bk}), T.bfloat16)" if program.partition_axis == "rows"
                   else f"b{position} = T.alloc_shared(({bk}, {sr}), T.bfloat16)")
        lines.extend(["                " + operand,
                      f"                acc{position} = T.alloc_fragment(({height}, {width}), T.float32)"])
    lines.extend([f"                for wave in T.serial({ceil(total_tiles / contract.grid_ctas)}):",
                  f"                    tile = bid + wave * {contract.grid_ctas}",
                  f"                    if tile < {total_tiles}:",
                  f"                        shifted = (tile + (rank + 1) * {total_tiles // contract.ranks}) % {total_tiles}",
                  f"                        row = shifted // {col_tiles}", f"                        col = shifted % {col_tiles}",
                  f"                        owner = row // {local_m // m}",
                  f"                        owner_row = row % {local_m // m}"])
    indent = "                        "
    eager = any(item.kind == "wait_complete" for item in program.instructions)
    expected = assemble(m, sr, n, program.threads, program.slots, tuple(map(len, groups)), eager, program.partition_axis)
    if expected.instructions != program.instructions:
        raise ValueError("backend requires a canonical regular instruction word")
    # Equal-shaped groups are folded into an explicit phase loop. Repeating
    # lexical T.Pipelined blocks on the same shared buffers currently causes
    # TileScale layout multiversioning to reshape them more than once.
    group_size = len(groups[0])
    lines.append(indent + f"for phase in T.serial({len(groups)}):")
    indent += "    "
    for position in range(group_size):
        lines.append(indent + f"T.clear(acc{position})")
    lines.append(indent + f"for k in T.Pipelined({local_k // bk}, num_stages={program.stages}):")
    if program.partition_axis == "rows":
        for position in range(group_size):
            lines.append(indent + f"    T.copy(A[row * {m} + (phase * {group_size} + {position}) * {sr}, k * {bk}], a{position})")
        lines.append(indent + f"    T.copy(B[k * {bk}, col * {n}], b)")
        for position in range(group_size):
            lines.append(indent + f"    T.gemm(a{position}, b, acc{position})")
    else:
        lines.append(indent + f"    T.copy(A[row * {m}, k * {bk}], a)")
        for position in range(group_size):
            lines.append(indent + f"    T.copy(B[k * {bk}, col * {n} + (phase * {group_size} + {position}) * {sr}], b{position})")
        for position in range(group_size):
            lines.append(indent + f"    T.gemm(a, b{position}, acc{position})")
    for position in range(group_size):
        wait_phases = [phase for phase in range(len(groups))
                       if ((phase * group_size + position == 0) if eager
                           else (phase * group_size + position) % program.slots == 0)]
        if len(wait_phases) == len(groups):
            lines.extend([indent + "T.tma_store_wait(0)", indent + f"T.sync_threads(0, {program.threads})"])
        else:
            for phase in wait_phases:
                lines.extend([indent + f"if phase == {phase}:", indent + "    T.tma_store_wait(0)",
                              indent + f"    T.sync_threads(0, {program.threads})"])
        slot = f"((phase * {group_size} + {position}) % {program.slots})"
        offset = f"(phase * {group_size} + {position}) * {sr}"
        destination = (f"owner_row * {m} + {offset} : owner_row * {m} + {offset} + {sr}, col * {n} : (col + 1) * {n}"
                       if program.partition_axis == "rows" else
                       f"owner_row * {m} : (owner_row + 1) * {m}, col * {n} + {offset} : col * {n} + {offset} + {sr}")
        lines.extend([indent + f"T.copy(acc{position}, out[{slot}, :, :])",
                      indent + f"T.sync_threads(0, {program.threads})", indent + "T.fence_proxy_async()",
                      indent + "T.atomic_add(",
                      indent + f"    C[{destination}],",
                      indent + f"    out[{slot}, :, :], use_tma=True, tma_wait=False,",
                      indent + "    tma_wait_complete=False, dst_pe=owner)"])
        if eager:
            lines.extend([indent + "T.tma_store_wait(0, False)", indent + f"T.sync_threads(0, {program.threads})"])
    lines.extend(["                T.tma_store_wait(0, False)",
                  f"                T.sync_threads(0, {program.threads})", "    return main", ""])
    return "\n".join(lines)


def compile_source(path, program, contract):
    """Compile an already emitted file; each rank only reads the same source."""
    path = Path(path)
    expected = emit_source(program, contract)
    if path.read_text() != expected:
        raise ValueError("emitted source does not match verified program")
    name = f"tilespan_synth_{program.key}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.build()
