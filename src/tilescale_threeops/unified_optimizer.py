"""Operator-name-free tile scheduling, resource screening and measured choice.

The backend supplies semantics and legal primitive alternatives. No kernel,
operator label, saved winner or benchmark variant enters this module.
Analytical costs are priors used for screening, not performance evidence.
"""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from math import ceil
from statistics import median


@dataclass(frozen=True)
class Hardware:
    sms: int = 132
    shared_bytes: int = 232448
    l2_bytes: int = 50 * 1024**2
    compute_tflops: float = 650.0
    l2_tb_s: float = 10.0
    dram_tb_s: float = 2.4
    link_gb_s: float = 350.0
    reduction_gb_s: float = 90.0
    transaction_us: float = 0.45
    lane_publish_us: float = 2.5
    signal_us: float = 0.12
    reduction_issue_us: float = 0.22


@dataclass(frozen=True)
class Publication:
    name: str
    shared_bytes: int
    transactions: int
    lane_fences: bool = False
    delayed_recycle: bool = False


@dataclass(frozen=True)
class Decision:
    reuse_rows: int = 12
    dependent_rows: int = 1
    publication: str = "native"
    stages: int = 4
    consumer_elements: int = 4096
    workers: int = 0
    consumer_order: str = "interleaved"
    traversal: str = "native"

    @property
    def key(self):
        return sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


@dataclass(frozen=True)
class Capabilities:
    publications: tuple[Publication, ...]
    reuse_rows: tuple[int, ...]
    dependent_rows: tuple[int, ...]
    consumer_elements: tuple[int, ...]
    workers: tuple[int, ...]
    consumer_orders: tuple[str, ...] = ("interleaved",)
    traversals: tuple[str, ...] = ("native",)
    minimum_stages: int = 2


@dataclass(frozen=True)
class TileProblem:
    rows: int
    columns: int
    reduction: int
    ranks: int
    input_rows_partitioned: bool
    sum_partials: bool
    output_replicated: bool
    inline_combine: bool
    native_rotations: tuple[int, ...]
    baseline: Decision
    capabilities: Capabilities
    tile_rows: int = 128
    tile_columns: int = 256
    tile_k: int = 64
    input_region_rows: int = 256

    def __post_init__(self):
        if min(self.rows, self.columns, self.reduction, self.ranks) <= 0 or self.ranks < 2:
            raise ValueError("positive distributed geometry required")
        if self.rows % (self.tile_rows * self.ranks) or self.columns % self.tile_columns:
            raise ValueError("tiles must respect equal rank shards")
        if self.reduction % self.tile_k or len(self.native_rotations) != self.ranks:
            raise ValueError("invalid reduction tiling or native schedule")
        if self.input_rows_partitioned and self.sum_partials:
            raise ValueError("this frontend contract requires one partitioned input dimension")


@dataclass(frozen=True)
class Event:
    key: str
    kind: str
    dependencies: tuple[str, ...]
    resource: str | None
    duration_us: float
    region: tuple[int, int, int] | None = None


@dataclass(frozen=True)
class EventGraph:
    events: tuple[Event, ...]
    terminals: tuple[str, ...]

    def simulate(self):
        """FIFO resource calendars plus explicit data-dependency edges."""
        completion, calendars = {}, {}
        for event in self.events:
            if event.key in completion or event.duration_us < 0:
                raise ValueError("duplicate event or negative duration")
            if any(key not in completion for key in event.dependencies):
                raise ValueError("dependency missing or graph not topologically ordered")
            ready = max((completion[key] for key in event.dependencies), default=0.0)
            start = max(ready, calendars.get(event.resource, 0.0)) if event.resource else ready
            end = start + event.duration_us
            completion[event.key] = end
            if event.resource:
                calendars[event.resource] = end
        if any(key not in completion for key in self.terminals):
            raise ValueError("missing terminal")
        return max((completion[key] for key in self.terminals), default=0.0), completion


def grouped(rows, columns, size):
    return [(row, col) for start in range(0, rows, size) for col in range(columns)
            for row in range(start, min(start + size, rows))]


def tile_order(problem, decision, rank):
    rows, columns = problem.rows // problem.tile_rows, problem.columns // problem.tile_columns
    shard = rows // problem.ranks
    if problem.input_rows_partitioned:
        local = [(rank * shard + row, col) for row, col in grouped(shard, columns, decision.reuse_rows)]
        remote = [(peer * shard + row, col)
                  for start in range(0, shard, decision.dependent_rows)
                  for col in range(columns) for row in range(start, min(start + decision.dependent_rows, shard))
                  for peer in range(problem.ranks) if peer != rank]
        return local + remote
    if decision.traversal == "row_major":
        return [(row, col) for row in range(rows) for col in range(columns)]
    if decision.traversal == "grouped" and problem.sum_partials and not problem.output_replicated:
        return [(owner * shard + row, col) for step in range(problem.ranks)
                for owner in ((rank + step) % problem.ranks,)
                for row, col in grouped(shard, columns, decision.reuse_rows)]
    order = grouped(rows, columns, decision.reuse_rows)
    shift = problem.native_rotations[rank] if decision.traversal == "native" else 0
    return order[shift:] + order[:shift]


def publication(problem, decision):
    return next(p for p in problem.capabilities.publications if p.name == decision.publication)


def shared_memory(problem, decision):
    input_bytes = 2 * problem.tile_k * (problem.tile_rows + problem.tile_columns)
    return decision.stages * input_bytes + publication(problem, decision).shared_bytes


def legal(problem, decision, hardware):
    caps = problem.capabilities
    domains = {"reuse_rows": caps.reuse_rows, "dependent_rows": caps.dependent_rows,
               "consumer_elements": caps.consumer_elements, "workers": caps.workers,
               "consumer_order": caps.consumer_orders, "traversal": caps.traversals,
               "publication": tuple(p.name for p in caps.publications)}
    return (all(getattr(decision, key) in values for key, values in domains.items())
            and caps.minimum_stages <= decision.stages <= problem.baseline.stages
            and 0 <= decision.workers < hardware.sms
            and shared_memory(problem, decision) <= hardware.shared_bytes)


def mutations(problem, decision, hardware):
    """Same coordinate transformations for every graph and every backend."""
    caps = problem.capabilities
    domains = {"reuse_rows": caps.reuse_rows, "dependent_rows": caps.dependent_rows,
               "publication": tuple(p.name for p in caps.publications), "consumer_elements": caps.consumer_elements,
               "workers": caps.workers, "consumer_order": caps.consumer_orders, "traversal": caps.traversals}
    input_bytes = 2 * problem.tile_k * (problem.tile_rows + problem.tile_columns)
    for field, values in domains.items():
        for value in values:
            if value == getattr(decision, field):
                continue
            candidate = replace(decision, **{field: value})
            available = hardware.shared_bytes - publication(problem, candidate).shared_bytes
            candidate = replace(candidate, stages=min(problem.baseline.stages, available // input_bytes))
            if legal(problem, candidate, hardware):
                yield field, candidate


def build_graph(problem, decision, hardware):
    """Instantiate primitive events from placement semantics and a schedule."""
    if not legal(problem, decision, hardware):
        raise ValueError("illegal tile schedule")
    events, terminals, inputs, produced = [], [], {}, {}
    m, n, k = problem.tile_rows, problem.tile_columns, problem.reduction
    rows, columns = problem.rows // m, problem.columns // n
    shard = rows // problem.ranks
    compute_workers = hardware.sms - decision.workers
    mode = publication(problem, decision)

    def append(key, kind, deps=(), resource=None, duration=0.0, region=None):
        events.append(Event(key, kind, tuple(deps), resource, duration, region))
        return key

    if problem.input_rows_partitioned:
        region_rows = problem.input_region_rows // m
        for owner in range(problem.ranks):
            for first in range(0, shard, region_rows):
                payload = min(region_rows, shard - first) * m * k * 2
                for target in range(problem.ranks):
                    if target == owner:
                        continue
                    transfer = append(f"input:{owner}:{first}:{target}", "transfer", resource=f"link:{owner}:{target}",
                                      duration=hardware.transaction_us + payload / (hardware.link_gb_s * 1000))
                    event = append(f"input-ready:{owner}:{first}:{target}", "publish", (transfer,),
                                   duration=hardware.signal_us)
                    for row in range(first, min(first + region_rows, shard)):
                        inputs[target, owner * shard + row] = event

    output_bytes = m * n * 2
    for rank in range(problem.ranks):
        order = tile_order(problem, decision, rank)
        wave_memory = {}
        previous_store = {}
        for start in range(0, len(order), compute_workers):
            wave = order[start : start + compute_workers]
            weight_bytes = len({column for _, column in wave}) * k * n * 2
            input_bytes = len({r for r, _ in wave}) * k * m * 2
            history = min(problem.rows * problem.columns * 2, hardware.l2_bytes) / 2
            working_set = weight_bytes + input_bytes + len(wave) * output_bytes + history
            miss_fraction = max(0.0, 1 - hardware.l2_bytes / max(working_set, 1))
            memory_us = (2 * k * (m + n)) / (hardware.l2_tb_s * 1e6 / hardware.sms)
            wave_memory[start // compute_workers] = memory_us + weight_bytes * miss_fraction / (hardware.dram_tb_s * 1e6)
        for tile_id, (row, col) in enumerate(order):
            cta = tile_id % compute_workers
            prefix = f"tile:{rank}:{row}:{col}"
            dependencies = (inputs[rank, row],) if (rank, row) in inputs else ()
            memory_us = wave_memory[tile_id // compute_workers]
            math_us = 2 * m * n * k / (hardware.compute_tflops * 1e6 / hardware.sms)
            pipeline_factor = 1 + max(0, 4 - decision.stages) * hardware.transaction_us / max(math_us, 1)
            compute = append(prefix, "matmul", dependencies, f"compute:{rank}:{cta}",
                             max(math_us * pipeline_factor, memory_us), (rank, row, col))
            publication_us = output_bytes / (hardware.dram_tb_s * 1e6 / hardware.sms)
            publication_us += mode.transactions * hardware.transaction_us
            if mode.lane_fences:
                publication_us += hardware.lane_publish_us
            if problem.inline_combine:
                publication_us += output_bytes / (hardware.link_gb_s * 1000 / hardware.sms)
            if mode.delayed_recycle:
                stage_deps = (compute,) + ((previous_store[cta],) if cta in previous_store else ())
                compute = append(prefix + ":stage", "stage", stage_deps,
                                 f"compute:{rank}:{cta}", hardware.transaction_us / 2)
            resource = f"store:{rank}:{cta}" if mode.delayed_recycle else f"compute:{rank}:{cta}"
            produced[rank, row, col] = append(prefix + ":ready", "publish", (compute,), resource,
                                             publication_us + (hardware.signal_us if problem.sum_partials and not problem.inline_combine else 0),
                                             (rank, row, col))
            previous_store[cta] = produced[rank, row, col]

    if not problem.sum_partials:
        terminals.extend(produced.values())
    else:
        for tile_id, (row, col) in enumerate(tile_order(problem, decision, 0)):
            deps = tuple(produced[rank, row, col] for rank in range(problem.ranks))
            if problem.inline_combine:
                terminals.append(append(f"consume:{row}:{col}", "consume", deps))
                continue
            if problem.output_replicated:
                if decision.consumer_order == "contiguous":
                    owner, worker = divmod(tile_id % (decision.workers * problem.ranks), decision.workers)
                else:
                    owner, worker = tile_id % problem.ranks, (tile_id // problem.ranks) % decision.workers
            else:
                owner, worker = row // shard, tile_id % decision.workers
            chunks = ceil(m * n / decision.consumer_elements)
            duration = output_bytes * problem.ranks / (hardware.reduction_gb_s * 1000 / decision.workers)
            duration += chunks * hardware.reduction_issue_us
            combined = append(f"reduce:{row}:{col}", "reduce", deps, f"consumer:{owner}:{worker}", duration)
            if problem.output_replicated:
                combined = append(f"broadcast:{row}:{col}", "transfer", (combined,),
                                  f"consumer:{owner}:{worker}", output_bytes / (hardware.link_gb_s * 1000 / decision.workers))
            terminals.append(append(f"consume:{row}:{col}", "consume", (combined,)))
    return EventGraph(tuple(events), tuple(terminals))


def estimate(problem, decision, hardware):
    return build_graph(problem, decision, hardware).simulate()[0]


@dataclass(frozen=True)
class Proposal:
    decision: Decision
    estimated_us: float
    transforms: tuple[str, ...]


def shortlist(problem, hardware, limit=7, depth=3, beam_width=6):
    """Bounded graph search, with family coverage to hedge model uncertainty."""
    base = Proposal(problem.baseline, estimate(problem, problem.baseline, hardware), ())
    seen, frontier = {base.decision: base}, [base]
    for _ in range(depth):
        level = []
        for parent in frontier:
            for field, candidate in mutations(problem, parent.decision, hardware):
                if candidate in seen:
                    continue
                proposal = Proposal(candidate, estimate(problem, candidate, hardware), parent.transforms + (field,))
                seen[candidate] = proposal
                level.append(proposal)
        ranked_level = sorted(level, key=lambda x: (x.estimated_us, len(x.transforms), x.decision.key))
        frontier = ranked_level[:max(1, beam_width // 2)]
        covered = {p.transforms[-1] for p in frontier}
        for proposal in ranked_level:
            if len(frontier) >= beam_width:
                break
            if proposal.transforms[-1] not in covered:
                frontier.append(proposal)
                covered.add(proposal.transforms[-1])
        for proposal in ranked_level:
            if len(frontier) >= beam_width:
                break
            if proposal not in frontier:
                frontier.append(proposal)
    ranked = sorted((p for p in seen.values() if p.transforms),
                    key=lambda x: (x.estimated_us, len(x.transforms), x.decision.key))
    chosen, covered = [], set()
    # Half the slots use model rank; half retain distinct change families.
    for proposal in ranked[: max(1, limit // 2)]:
        chosen.append(proposal)
        covered.update(proposal.transforms)
    for proposal in ranked:
        if len(chosen) >= limit:
            break
        if set(proposal.transforms) - covered:
            chosen.append(proposal)
            covered.update(proposal.transforms)
    for proposal in ranked:
        if len(chosen) >= limit:
            break
        if proposal not in chosen:
            chosen.append(proposal)
    return chosen, {"model_evaluations": len(seen), "measurement_budget": limit,
                    "search_depth": depth, "beam_width": beam_width,
                    "baseline_estimated_us": base.estimated_us,
                    "model_status": "uncalibrated analytical priors; measured validation required"}


def refinement(problem, hardware, incumbent, tried, limit=4):
    """Use the same graph edits around a measured incumbent; no fitted labels."""
    proposals = [Proposal(candidate, estimate(problem, candidate, hardware), (field,))
                 for field, candidate in mutations(problem, incumbent, hardware)
                 if candidate not in tried]
    proposals.sort(key=lambda p: (p.estimated_us, p.decision.key))
    chosen, covered = [], set()
    for proposal in proposals:
        if len(chosen) >= limit:
            break
        if proposal.transforms[-1] not in covered:
            chosen.append(proposal)
            covered.add(proposal.transforms[-1])
    for proposal in proposals:
        if len(chosen) >= limit:
            break
        if proposal not in chosen:
            chosen.append(proposal)
    return chosen


def select_measured(results, minimum_gain=0.005, minimum_win_fraction=0.8):
    """One conservative rule for every graph. None means keep the original."""
    accepted = []
    for decision, pairs, valid in results:
        if not valid or not pairs or any(a <= 0 or b <= 0 for a, b in pairs):
            continue
        speedup = median(a / b for a, b in pairs)
        wins = sum(a > b for a, b in pairs) / len(pairs)
        if speedup >= 1 + minimum_gain and wins >= minimum_win_fraction:
            accepted.append((speedup, decision))
    return max(accepted, key=lambda x: (x[0], x[1].key))[1] if accepted else None
