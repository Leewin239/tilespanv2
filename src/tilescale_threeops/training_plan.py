"""Opt-in joint execution and retention plans for Qwen Megatron training.

Baselines use immutable upstream kernels at their default physical-SM grid.
Retention and backward overlap are explicit plan fields, independent of the
historical path configuration switches.
"""

from dataclasses import asdict
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

from .collective_plan import CollectiveExecutionPlan
from .readiness import CounterContract
from .lifecycle import Lifecycle


SOURCE_PATHS = {
    "ag": ("allgather_gemm/example_allgather_gemm_specialized.py", "ag_gemm_sm_specialized_kernel"),
    "rs": ("gemm_reducescatter/example_gemm_rs_specialized.py", "gemm_rs_specialized_kernel"),
    "ar": ("gemm_allreduce/example_gemm_ar_specialized.py", "gemm_ar_sm_specialized_kernel"),
}
from .adapter import Geometry
UPSTREAM_COMMIT = "71e71457d40ed6e6a2dad297936bfdbff21d104b"


def validate_payload(payload, ranks, sms, shapes):
    if payload.get("schema") != 1 or ranks != 2 or sms != 132:
        raise ValueError("component-one training currently requires schema1 and TP2 H100")
    if payload.get("baseline") != "unmodified_upstream_defaults":
        raise ValueError("component-one training must use unmodified upstream defaults as baseline")
    retained = payload.get("retained_values", [])
    if (not isinstance(retained, list) or len(retained) != len(set(retained))
            or set(retained) - {"gathered_input", "activation", "gate_up"}):
        raise ValueError("unsupported retained tensor values")
    if Lifecycle.parse(payload) is None and "gate_up" in retained and "activation" not in retained:
        raise ValueError("current packed backward requires retained activation")
    if type(payload.get("overlap_backward", False)) is not bool:
        raise ValueError("backward overlap must be a boolean")
    if type(payload.get("overlap_gradient_gather", True)) is not bool:
        raise ValueError("gradient gather overlap must be a boolean")
    if payload.get("overlap_backward") and "activation" not in retained:
        raise ValueError("backward overlap requires retained activation for local weight gradient")
    aliases = payload.get("alias_outputs", [])
    if not isinstance(aliases, list) or aliases not in ([], ["ar"]):
        raise ValueError("only the immediately consumed attention projection output supports alias handoff")
    if type(payload.get("fuse_residual_norm", False)) is not bool:
        raise ValueError("residual normalization handoff must be boolean")
    if type(payload.get("forward_graph", False)) is not bool:
        raise ValueError("forward task batching must be boolean")
    if payload.get("forward_graph") and (payload.get("readiness") or payload.get("early_initialize")
            or payload.get("plans") or payload.get("programs")
            or payload.get("launch_policy", "regular") != "regular"):
        raise ValueError("captured task groups currently require reset-based original kernels and regular launch")
    if payload.get("launch_policy", "regular") not in ("regular", "guarded_static"):
        raise ValueError("unsupported kernel invocation policy")
    plans = payload.get("plans", {})
    programs = payload.get("programs", {})
    ready = payload.get("readiness", {})
    if set(ready) - {"ag", "rs", "ar"} or any(value != "monotone" for value in ready.values()):
        raise ValueError("unsupported readiness transformation")
    rs_owner_init = plans.get("rs", {}).get("epilogue") == "owner_initialize"
    if ("rs" in ready) != rs_owner_init:
        raise ValueError("RS readiness requires exactly the owner-initialized output protocol")
    if rs_owner_init and payload.get("early_initialize"):
        raise ValueError("owner initialization replaces the separate RS clear")
    if set(payload.get("early_initialize", ())) - {"rs"}:
        raise ValueError("unsupported initialization movement")
    if payload.get("early_initialize") and ready.get("ag") != "monotone":
        raise ValueError("early RS initialization requires the retained explicit AG completion rendezvous")
    if "lifecycle_ir" in payload:
        ir = payload["lifecycle_ir"]
        counters, initialization = dict(ir["counters"]), dict(ir["initialization"])
        if set(counters) != {"input_region", "partial_region"} or set(initialization) != {"reduction_scratch"}:
            raise ValueError("lifecycle sites do not match the Qwen semantic binding")
        if any(mode not in ("reset", "monotone") for mode in counters.values()):
            raise ValueError("invalid counter protocol in lifecycle IR")
        expected = {binding: "monotone" for site, binding in (("input_region", "ag"), ("partial_region", "ar"))
                    if counters[site] == "monotone"}
        early = ["rs"] if initialization["reduction_scratch"] == "before_gate" else []
        if initialization["reduction_scratch"] not in ("at_writer", "before_gate") or ready != expected or payload.get("early_initialize", []) != early:
            raise ValueError("lowered training controls differ from the synthesized lifecycle program")
    if set(plans) - SOURCE_PATHS.keys() or set(programs) - {"rs"} or set(plans) & set(programs):
        raise ValueError("unknown or conflicting training kernel bindings")
    for op, data in plans.items():
        plan = CollectiveExecutionPlan(**data)
        if plan.op != op or (plan.rows, plan.columns, plan.reduction) != shapes[op] or plan.ranks != ranks:
            raise ValueError("generated plan does not match the decoder geometry")
        if plan.execution_mode != "fused" or plan.grid_ctas != sms:
            raise ValueError("training adapter currently requires resident fused schedules on the physical-SM grid")
        if op == "ag" and (plan.tile_rows != 128 or plan.comm_row_tiles != 2):
            raise ValueError("training AG signal allocation currently requires 256-row input regions")
        if op == "rs" and plan.epilogue == "owner_consume":
            raise ValueError("experimental ownership-changing scratch contracts are not bound to training")
        if op == "rs" and rs_owner_init and (plan.tile_rows, plan.tile_columns) != (128, 256):
            raise ValueError("training RS initialization currently requires 128x256 output regions")
        if op == "rs" and rs_owner_init:
            from .unified_optimizer import Hardware
            shared = 2 * (plan.stages * plan.tile_k * (plan.tile_rows + plan.tile_columns)
                          + plan.tile_rows * plan.tile_columns)
            if plan.stages < 2 or shared > Hardware().shared_bytes:
                raise ValueError("owner publication exceeds the training shared-memory budget")
        if op == "ar" and (plan.tile_rows, plan.tile_columns) != (128, 256):
            raise ValueError("training AR currently requires the established signal allocation")
        if op in ready and plan.signal_cohort != 1:
            raise ValueError("generation-counted training requires one publication per readiness region")


@lru_cache(maxsize=3)
def upstream_factory(root, op):
    root = Path(root)
    relative, function = SOURCE_PATHS[op]
    relative = "examples/distributed/" + relative
    path = root / relative
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM_COMMIT:
        raise ValueError("upstream revision differs from the established baseline")
    committed = subprocess.check_output(["git", "-C", str(root), "show", f"HEAD:{relative}"])
    if path.read_bytes() != committed:
        raise ValueError(f"upstream baseline source is modified: {path}")
    name = f"tilespan_training_upstream_{op}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return getattr(module, function), {"path": str(path), "sha256": hashlib.sha256(committed).hexdigest(),
                                      "commit": revision}


@lru_cache(maxsize=2)
def load_training_payload(path):
    path = Path(path).resolve()
    payload = json.loads(path.read_text())
    payload["loaded_path"] = str(path)
    payload["loaded_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return payload


def install_training_kernels(rank, ranks, sms, config, geometry, layer_count):
    m, h, f, projection = geometry
    shapes = Geometry(m, h, f, layer_count, ranks, projection).kernels()
    path = os.environ.get("TILESPAN_TRAIN_PLAN")
    if not path:
        return None
    if config.name != "original":
        raise ValueError("component-one training comparisons require THREEOPS_CONFIG=original; legacy path optimizations must be off")
    payload = load_training_payload(path)
    validate_payload(payload, ranks, sms, shapes)
    lifecycle = Lifecycle.parse(payload)
    kernels, metadata, grids, workers = {}, {}, {}, {}
    root = payload["upstream_root"]
    for op, shape in shapes.items():
        original, provenance = upstream_factory(root, op)
        original_args = (*shape, ranks, 128, 256, 64, 256, 12, 4)
        monotone = op in payload.get("readiness", {})
        if lifecycle and ((op == "ag" and lifecycle.native_fc1) or (op == "rs" and lifecycle.native_fc2)):
            from .kernels.ag import ag_gemm_sm_specialized_kernel
            from .kernels.rs import gemm_rs_specialized_kernel
            factory = ag_gemm_sm_specialized_kernel if op == "ag" else gemm_rs_specialized_kernel
            grid = payload.get("ag_grid", sms) if op == "ag" else sms
            if grid not in (116, 132):
                raise ValueError("unsupported H100 launch grid")
            kernels[op] = factory(*original_args, True, grid_ctas=grid, weight_nk=True)
            source = Path(__file__).parent / "kernels" / f"{op}.py"
            metadata[op] = {"kind": "native_weight_nk", "baseline": provenance,
                            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
            grids[op], workers[op] = grid, 4 if op == "ag" else 0
        elif op in payload.get("plans", {}) or monotone:
            plan = (CollectiveExecutionPlan(**payload["plans"][op]) if op in payload.get("plans", {})
                    else CollectiveExecutionPlan(op, *shape, ranks, sms, {"ag": 4, "ar": 16}[op]))
            kernels[op] = plan.compile(cumulative_signals=monotone)
            metadata[op] = {"kind": "generated_decision", "plan": asdict(plan), "baseline": provenance}
            grids[op], workers[op] = plan.grid_ctas, plan.comm_ctas
            if monotone:
                increments = (min(plan.comm_ctas * 2, plan.reduction // (plan.tile_k * plan.comm_k_tiles))
                              if op == "ag" else 1 if op == "rs" else ranks)
                regions = plan.rows // (plan.tile_rows * plan.comm_row_tiles) if op == "ag" else (plan.rows // plan.tile_rows) * (plan.columns // plan.tile_columns)
                counter = CounterContract(increments, regions, end_quiescent=True)
                metadata[op]["readiness"] = {"policy": "monotone", "increments": increments, "regions": regions,
                                            "entry_rendezvous": "retained",
                                            "certificate": counter.certificate()}
        elif op in payload.get("programs", {}):
            from .tile_synthesis import Contract, TileProgram, compile_source, verify
            program_path = Path(payload["programs"][op]).resolve()
            serialized = json.loads(program_path.read_text())
            program, contract = TileProgram.from_dict(serialized["program"]), Contract(**serialized["contract"])
            if (contract.rows, contract.columns, contract.reduction, contract.ranks, contract.grid_ctas) != (*shape, ranks, sms):
                raise ValueError("synthesized program does not match the real training contract")
            kernels[op] = compile_source(program_path.with_suffix(".generated.py"), program, contract)
            metadata[op] = {"kind": "synthesized_source", "program": asdict(program),
                            "certificate": verify(program, contract), "baseline": provenance,
                            "source_sha256": hashlib.sha256(program_path.with_suffix(".generated.py").read_bytes()).hexdigest()}
            grids[op], workers[op] = contract.grid_ctas, 0
        else:
            kernels[op] = original(*original_args, 4096) if op == "ar" else original(*original_args, True)
            metadata[op] = {"kind": "unmodified_upstream", "baseline": provenance}
            grids[op], workers[op] = sms, {"ag": 4, "rs": 0, "ar": 16}[op]
    if "rs" in payload.get("early_initialize", ()):
        metadata["rs"]["initialization"] = {"location": "before_input_producer", "reuse_completion_gate": "ag_end",
                                             "backward_retains_output_scratch": False}
    if payload.get("launch_policy") == "guarded_static":
        for item in metadata.values():
            item["launch_policy"] = "guarded_static"
    if rank == 0:
        print("TILESPAN_TRAINING_PLAN " + json.dumps({"path": payload["loaded_path"],
              "sha256": payload["loaded_sha256"], "mode": payload.get("name", "unnamed"),
              "legacy_paths": "off", "retained_values": payload.get("retained_values", []),
              "lifecycle": payload.get("lifecycle"),
              "overlap_backward": payload.get("overlap_backward", False),
              "overlap_gradient_gather": payload.get("overlap_gradient_gather", True),
              "alias_outputs": payload.get("alias_outputs", []),
              "fuse_residual_norm": payload.get("fuse_residual_norm", False),
              "forward_graph": payload.get("forward_graph", False),
              "region_scope": (("captured MLP including layout policy " + str((lifecycle.native_fc1, lifecycle.native_fc2)))
                               if lifecycle and payload.get("forward_graph") else
                               "input copy, transpose and activation included in captured regions"
                               if payload.get("forward_graph") else "collective calls"),
              "bindings": metadata}), flush=True)
    return kernels, metadata, grids, workers
