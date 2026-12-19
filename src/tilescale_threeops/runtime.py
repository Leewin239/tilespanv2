"""Distributed buffers and forward calls for the retained experiment."""

from contextlib import contextmanager

import torch
import torch.distributed as dist
import torch.nn.functional as F
import tilelang
import tilelang.language as T
from tilelang.distributed import allocator as allocator_module
from tilelang.distributed.allocator import get_allocator

from .kernels.ag import ag_gemm_sm_specialized_kernel, reset_ag_gemm_specialized_state_kernel
from .kernels.rs import gemm_rs_specialized_kernel
from .kernels.ar import gemm_ar_sm_specialized_kernel as optimized_ar
from .kernels.baseline_ar import gemm_ar_sm_specialized_kernel as baseline_ar
from .kernels.baseline_ar import reset_gemm_ar_specialized_state_kernel
from .vmm import vmm_tensor_view
from .training_plan import install_training_kernels, load_training_payload
from .lifecycle import Lifecycle
import os
from .component_timing import begin as begin_region, finish as finish_region
from .readiness import CounterContract, CounterEpoch


@contextmanager
def compatible_vmm_views():
    """Apply the Torch2.4 multicast-view fallback to every allocation site."""
    original = allocator_module.tensor_from_ptr

    def wrap_ptr(ptr, shape, dtype, device, take_ownership=False, _owner=None):
        try:
            return original(ptr, shape, dtype, device, take_ownership, _owner=_owner)
        except RuntimeError as error:
            if take_ownership or "CUDA error: invalid argument" not in str(error):
                raise
            return vmm_tensor_view(ptr, shape, dtype, device, _owner)

    allocator_module.tensor_from_ptr = wrap_ptr
    try:
        yield
    finally:
        allocator_module.tensor_from_ptr = original


@tilelang.jit(compile_once=True)
def rank_barrier_kernel(ranks):
    @T.prim_func
    def main(barrier: T.Tensor((ranks,), T.int32)):
        with T.Kernel(1, threads=32):
            T.barrier_blocks(barrier)
            T.fence_sys()

    return main


class LayerBuffers:
    """Per-layer saved input and shared forward scratch for one microbatch."""

    def __init__(self, rank, ranks, group, config, owner, layer_count, geometry):
        self.rank, self.ranks, self.group = rank, ranks, group
        self.config = config
        self.M, self.H, self.Fdim, self.P = geometry
        self.local_M, self.local_F = self.M // ranks, self.Fdim // ranks
        tokens, hidden, ffn = self.M, self.H, self.Fdim
        self.owns_allocator = owner is None
        # Preserve the long-run allocation budget, with extra scratch headroom.
        with compatible_vmm_views():
            self.allocator = (
                owner.allocator
                if owner
                else get_allocator(
                    size=2**29 + 2 * tokens * (ffn + hidden),
                    device=f"cuda:{rank}",
                    is_distributed=True,
                    local_rank=rank,
                    num_local_ranks=ranks,
                    group=group,
                    use_vmm=True,
                    mcast_size=2 * tokens * hidden * (layer_count + 1) + 65536 * layer_count,
                )
            )
            self._allocate(owner)

        self.ag_grid_ctas, self.rs_grid_ctas = 80, 80
        self.ar_grid_ctas = torch.cuda.get_device_properties(rank).multi_processor_count
        self.ag_comm_ctas, self.ar_comm_ctas = 4, 16
        component = install_training_kernels(rank, ranks, self.ar_grid_ctas, config, geometry, layer_count)
        self.retain_input = config.ag
        self.retain_gate_up = config.rs
        self.retain_activation = config.ag or config.rs
        self.overlap_backward = config.rs
        self.overlap_gradient_gather = config.rs
        self.forward_graph_enabled = False
        self.capturing_forward = False
        self.forward_graphs = {}
        self.alias_projection_output = config.ar
        self.mlp_generation = 0
        self.projection_calls = 0
        self.lifecycle = Lifecycle.parse(load_training_payload(os.environ["TILESPAN_TRAIN_PLAN"])) if component else None
        if component:
            retained = load_training_payload(os.environ["TILESPAN_TRAIN_PLAN"]).get("retained_values", [])
            self.retain_input = "gathered_input" in retained
            self.retain_gate_up = "gate_up" in retained
            self.retain_activation = "activation" in retained
            self.overlap_backward = load_training_payload(os.environ["TILESPAN_TRAIN_PLAN"]).get("overlap_backward", False)
            self.overlap_gradient_gather = self.overlap_backward and load_training_payload(
                os.environ["TILESPAN_TRAIN_PLAN"]).get("overlap_gradient_gather", True)
            self.forward_graph_enabled = load_training_payload(os.environ["TILESPAN_TRAIN_PLAN"]).get("forward_graph", False)
            self.alias_projection_output = "ar" in load_training_payload(os.environ["TILESPAN_TRAIN_PLAN"]).get("alias_outputs", [])
        self.component_metadata = None
        self.rs_initialize_early = config.rs
        if component:
            kernels, self.component_metadata, grids, workers = component
            self.ag, self.rs, self.ar = (kernels[key] for key in ("ag", "rs", "ar"))
            self.ag_grid_ctas, self.rs_grid_ctas, self.ar_grid_ctas = (grids[key] for key in ("ag", "rs", "ar"))
            self.ag_comm_ctas, self.ar_comm_ctas = workers["ag"], workers["ar"]
            self.rs_initialize_early = "initialization" in self.component_metadata["rs"]
        else:
            self.ag = ag_gemm_sm_specialized_kernel(
                tokens,
                2 * ffn,
                hidden,
                ranks,
                128,
                256,
                64,
                256,
                12,
                4,
                True,
                grid_ctas=80,
                defer_tma_writeback=config.ag,
            )
            self.rs = gemm_rs_specialized_kernel(
                tokens,
                hidden,
                ffn,
                ranks,
                128,
                128 if config.rs else 256,
                128 if config.rs else 64,
                256,
                12,
                3 if config.rs else 4,
                True,
                grid_ctas=80,
                local_first=config.rs,
            )
            self.ar = (
                optimized_ar(
                    tokens,
                    hidden,
                    self.P // ranks,
                    ranks,
                    128,
                    256,
                    64,
                    256,
                    12,
                    4,
                    8192,
                    grid_ctas=torch.cuda.get_device_properties(rank).multi_processor_count,
                    row_major=True,
                    contiguous_reduction=True,
                )
                if config.ar
                else baseline_ar(
                    tokens,
                    hidden,
                    self.P // ranks,
                    ranks,
                    128,
                    256,
                    64,
                    256,
                    12,
                    4,
                    4096,
                )
            )
        self.ag_reset = reset_ag_gemm_specialized_state_kernel(tokens // 256, ranks, 256)
        self.ar_reset = reset_gemm_ar_specialized_state_kernel(tokens // 128 * (hidden // 256), 256)
        self.barrier = rank_barrier_kernel(ranks)
        for kernel in (self.ag, self.ag_reset, self.rs, self.ar, self.ar_reset, self.barrier):
            kernel.initialize(allocator=self.allocator)
        if self.component_metadata and self.component_metadata["ag"].get("launch_policy") == "guarded_static":
            from .static_launch import StaticLaunch
            stable_tensors = tuple(value for value in vars(self).values() if isinstance(value, torch.Tensor))
            for name in ("ag", "rs", "ar", "ag_reset", "ar_reset", "barrier"):
                wrapped = StaticLaunch(getattr(self, name), tensor_type=torch.Tensor,
                                       current_device=torch.cuda.current_device,
                                       current_stream=lambda: torch.cuda.current_stream().cuda_stream,
                                       stable_tensors=stable_tensors,
                                       label=f"layer{getattr(self, 'layer_number', 'initializing')}/{name}")
                setattr(self, name, wrapped)
        self.ag_epoch = None
        self.rs_epoch = None
        self.ar_epoch = None
        if self.component_metadata:
            for op in ("ag", "rs", "ar"):
                readiness = self.component_metadata[op].get("readiness")
                if readiness:
                    counter = CounterContract(readiness["increments"], readiness["regions"], end_quiescent=True)
                    if op == "ag":
                        self.ag_epoch = CounterEpoch(counter)
                    elif op == "rs":
                        # Output scratch and its generation domain are shared
                        # across layers, just like the AR partial-output domain.
                        self.rs_epoch = owner.rs_epoch if owner else CounterEpoch(counter)
                        if owner:
                            self.rs_mcast_signal, self.rs_local_signal = owner.rs_mcast_signal, owner.rs_local_signal
                        else:
                            with compatible_vmm_views():
                                self.rs_mcast_signal, self.rs_local_signal = self.allocator._allocate_mcast_tensor(
                                    (counter.regions,), torch.uint32)
                            reset = reset_gemm_ar_specialized_state_kernel(counter.regions, 256)
                            reset.initialize(allocator=self.allocator)
                            reset(self.rs_local_signal)
                    else:
                        self.ar_epoch = owner.ar_epoch if owner else CounterEpoch(counter)
                        if owner is None:
                            self.ar_reset(self.ar_local_signal)
        self.ag_reset(self.ag_local_signal, self.ag_barriers, False)
        torch.cuda.synchronize()
        dist.barrier(group)

    def label_launches(self, layer):
        from .static_launch import StaticLaunch
        for name in ("ag", "rs", "ar", "ag_reset", "ar_reset", "barrier"):
            function = getattr(self, name)
            if isinstance(function, StaticLaunch):
                function.label = f"layer{layer}/{name}"

    def _allocate(self, owner):
        def tensor(shape, dtype=torch.bfloat16):
            return tilelang.tensor(shape, dtype, allocator=self.allocator)

        multicast, local = self.allocator._allocate_mcast_tensor((self.M * self.H,), torch.bfloat16)
        self.mcast_A, self.gathered_A = multicast.view(self.M, self.H), local.view(self.M, self.H)
        self.ag_mcast_signal, self.ag_local_signal = self.allocator._allocate_mcast_tensor(
            (self.M // 256,),
            torch.uint32,
        )
        if owner:
            self.mcast_C, self.local_C = owner.mcast_C, owner.local_C
            self.ar_mcast_signal, self.ar_local_signal = (
                owner.ar_mcast_signal,
                owner.ar_local_signal,
            )
            self.raw, self.down = owner.raw, owner.down
        else:
            multicast, local = self.allocator._allocate_mcast_tensor(
                (self.M * self.H,), torch.bfloat16
            )
            self.mcast_C, self.local_C = multicast.view(self.M, self.H), local.view(self.M, self.H)
            self.ar_mcast_signal, self.ar_local_signal = self.allocator._allocate_mcast_tensor(
                (self.M // 128 * (self.H // 256),),
                torch.uint32,
            )
            self.raw = tensor((self.M, 2 * self.local_F))
            self.down = tensor((self.local_M, self.H))
        self.ag_barriers = tensor((2, self.ranks), torch.int32).zero_()
        self.pre_signal = tensor((self.ranks,), torch.int32).zero_()
        self.post_signal = tensor((self.ranks,), torch.int32).zero_()

    def mlp_projection(self, x, weight_kn, targets=None):
        ticket = None if self.capturing_forward else begin_region(self, "ag")
        if self.rs_initialize_early:
            # The AG's rank rendezvous orders this clear before RS writes.
            self.down.zero_()
        raw = targets[1] if targets is not None else (torch.empty_like(self.raw) if self.retain_gate_up else self.raw)
        # Counter freshness does not prove cross-stream admission/progress.
        # Keep the entry rendezvous even when reset-free readiness is used.
        self.barrier(self.pre_signal)
        if self.ag_epoch is not None:
            self.ag_epoch.next()
        inputs = (
            x,
            weight_kn,
            self.mcast_A,
            self.gathered_A,
            self.ag_mcast_signal,
            self.ag_local_signal,
            self.ag_barriers,
            raw,
            self.ag_comm_ctas,
        )
        if self.ag_epoch is not None:
            self.ag(*inputs, self.ag_epoch.invocation)
        else:
            self.ag(*inputs)
        if self.ag_epoch is None:
            self.ag_reset(self.ag_local_signal, self.ag_barriers, True)
        else:
            self.barrier(self.post_signal)
        finish_region(ticket)
        if self.retain_input and (self.lifecycle is None or self.lifecycle.delivery == "local_copy"):
            begin = self.rank * self.local_M
            self.gathered_A[begin : begin + self.local_M].copy_(x)
        if targets is not None:
            from .kernels.activation import swiglu_forward_packed
            swiglu_forward_packed(self.M, self.local_F)(raw, targets[0])
            return targets[0], raw
        gate, up = raw.split(self.local_F, dim=1)
        return F.silu(gate) * up, raw

    def mlp_scatter(self, activation, weight_kn, residual):
        ticket = None if self.capturing_forward else begin_region(self, "rs")
        if self.rs_epoch is not None:
            # Retain admission ordering. Each owner overwrites its local
            # partial, publishes initialization, then peers may accumulate.
            self.barrier(self.pre_signal)
            self.rs(activation, weight_kn, self.down, self.rs_mcast_signal,
                    self.rs_local_signal, self.rs_epoch.next())
        else:
            if not self.rs_initialize_early:
                self.down.zero_()
                self.barrier(self.pre_signal)
            self.rs(activation, weight_kn, self.down)
        self.barrier(self.post_signal)
        finish_region(ticket)
        return self.down + residual

    def attention_projection(self, x, weight_kn):
        self.projection_calls += 1
        ticket = begin_region(self, "ar")
        if self.ar_epoch is None:
            self.ar_reset(self.ar_local_signal)
        self.barrier(self.pre_signal)
        inputs = (
            x, weight_kn, self.local_C, self.mcast_C, self.ar_mcast_signal, self.ar_local_signal, self.ar_comm_ctas
        )
        if self.ar_epoch is not None:
            self.ar(*inputs, self.ar_epoch.next())
        else:
            self.ar(*inputs)
        self.barrier(self.post_signal)
        begin = self.rank * self.local_M
        local = self.local_C[begin : begin + self.local_M]
        # The native bias/dropout/add consumer materializes the residual
        # before the next layer reuses this shared projection scratch.
        result = local if self.alias_projection_output else local.clone()
        finish_region(ticket)
        return result

    def close(self):
        for cached in self.forward_graphs.values():
            cached.graph.reset()
        self.forward_graphs.clear()
        if self.owns_allocator:
            self.allocator.close()
