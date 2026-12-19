"""Training rules retained from the validated forward/backward paths."""

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .kernels.activation import swiglu_backward_packed
from .kernels.residual_norm import ar_residual_rmsnorm_kernel, ar_residual_rmsnorm_backward_kernel


class MLPFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, fc1_weight, fc2_weight, buffers):
        policy = buffers.lifecycle
        buffers.mlp_generation += 1
        ctx.overlap_dx = buffers.execution.policy.overlap_dx
        ctx.generation = buffers.mlp_generation

        def project(value, weight):
            native = policy and policy.native_fc1
            return buffers.mlp_projection(value, weight if native else weight.T.contiguous())

        def scatter(value, weight, skip):
            native = policy and policy.native_fc2
            return buffers.mlp_scatter(value, weight if native else weight.T.contiguous(), skip)

        if policy and ((policy.native_fc1 and not fc1_weight.is_contiguous())
                       or (policy.native_fc2 and not fc2_weight.is_contiguous())):
            raise ValueError("direct NK kernels require contiguous model weights")
        if buffers.execution.policy.joined:
            from .forward_graph import execute
            if not (buffers.forward_graph_enabled and policy and policy.native_fc1 and policy.native_fc2
                    and buffers.retain_gate_up and buffers.retain_activation):
                raise ValueError("Joined execution requires the native XZA graph policy")
            def packed(value, w1):
                old = buffers.forward_graphs.get("ag")
                targets = old.outputs if old else (value.new_empty((buffers.M, buffers.local_F)),
                                                    torch.empty_like(buffers.raw))
                return buffers.mlp_projection(value, w1, targets)
            activation, gate_up = execute(buffers, "joined", packed,
                (x, fc1_weight), (0,))
            output = execute(buffers, "rs", scatter,
                (activation, fc2_weight, residual), (2,))
        elif buffers.forward_graph_enabled:
            from .forward_graph import execute
            activation, gate_up = execute(buffers, "ag",
                project,
                (x, fc1_weight), (0,))
            output = execute(buffers, "rs",
                scatter,
                (activation, fc2_weight, residual), (2,))
        else:
            activation, gate_up = project(x, fc1_weight)
            output = scatter(activation, fc2_weight, residual)
        ctx.buffers = buffers
        ctx.save_for_backward(
            x,
            fc1_weight,
            fc2_weight,
            gate_up if buffers.retain_gate_up else None,
            activation if buffers.retain_activation else None,
            buffers.gathered_A.clone() if policy and policy.delivery == "clone" else None,
        )
        return output

    @staticmethod
    def backward(ctx, grad):
        x, fc1_weight, fc2_weight, gate_up, activation, saved_x = ctx.saved_tensors
        h = ctx.buffers
        if h.lifecycle and ctx.generation != h.mlp_generation:
            raise RuntimeError("MLP buffers reused before backward; only one outstanding microbatch supported")
        grad = grad.contiguous()
        full_x = (
            (saved_x if saved_x is not None else h.gathered_A)
            if h.retain_input
            else torch.empty(
                (h.M, h.H),
                device=x.device,
                dtype=x.dtype,
            )
        )
        if not h.retain_input:
            dist.all_gather_into_tensor(full_x, x.contiguous(), group=h.group)
        full_grad = torch.empty((h.M, h.H), device=grad.device, dtype=grad.dtype)
        gather = dist.all_gather_into_tensor(full_grad, grad, group=h.group, async_op=h.overlap_gradient_gather)

        if h.lifecycle or h.retain_activation:
            gate_up = gate_up if gate_up is not None else full_x @ fc1_weight.T
            if activation is None:
                gate, up = gate_up.chunk(2, dim=1)
                activation = F.silu(gate) * up
            if h.overlap_gradient_gather:
                local_rows = slice(h.rank * h.local_M, (h.rank + 1) * h.local_M)
                peer_rank = 1 - h.rank
                peer_rows = slice(peer_rank * h.local_M, (peer_rank + 1) * h.local_M)
                local_dw2 = grad.T @ activation[local_rows]
                gather.wait()
            dact = full_grad @ fc2_weight
            if h.lifecycle and h.lifecycle.backward == "split":
                gate, up = gate_up.chunk(2, dim=1)
                dgate_up = torch.cat((torch.ops.aten.silu_backward(dact * up, gate),
                                      dact * F.silu(gate)), dim=1)
            else:
                dgate_up = torch.empty_like(gate_up)
                swiglu_backward_packed(h.M, h.local_F)(gate_up, dact, dgate_up)
            dx = torch.empty_like(x)
            if h.overlap_backward or ctx.overlap_dx:
                dx_full = dgate_up @ fc1_weight
                scatter = dist.reduce_scatter_tensor(dx, dx_full, group=h.group, async_op=True)
            dw1 = dgate_up.T @ full_x
            dw2 = (
                torch.addmm(local_dw2, full_grad[peer_rows].T, activation[peer_rows])
                if h.overlap_gradient_gather
                else full_grad.T @ activation
            )
            if h.overlap_backward or ctx.overlap_dx:
                scatter.wait()
                h.execution.scatter_calls += 1
            else:
                dist.reduce_scatter_tensor(dx, dgate_up @ fc1_weight, group=h.group)
        else:
            # Original TileScale MLP recomputes its local FFN for backward.
            gate, up = fc1_weight.chunk(2, dim=0)
            with torch.enable_grad():
                probe = full_x.detach().requires_grad_(True)
                wg = gate.T.contiguous().detach().requires_grad_(True)
                wu = up.T.contiguous().detach().requires_grad_(True)
                wd = fc2_weight.T.contiguous().detach().requires_grad_(True)
                partial = (F.silu(probe @ wg) * (probe @ wu)) @ wd
                dx_full, dwg, dwu, dwd = torch.autograd.grad(
                    partial, (probe, wg, wu, wd), full_grad
                )
            dw1 = torch.cat((dwg.T, dwu.T), dim=0)
            dw2 = dwd.T
            dx = torch.empty_like(x)
            dist.reduce_scatter_tensor(dx, dx_full.contiguous(), group=h.group)
        return dx, grad, dw1, dw2, None


class ProjectionFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, buffers):
        ctx.buffers = buffers
        weight_kn = weight.T.contiguous()
        ctx.save_for_backward(x, weight_kn)
        return buffers.attention_projection(x, weight_kn)

    @staticmethod
    def backward(ctx, grad):
        x, weight_kn = ctx.saved_tensors
        h = ctx.buffers
        full_grad = torch.empty((h.M, h.H), device=grad.device, dtype=grad.dtype)
        dist.all_gather_into_tensor(full_grad, grad.contiguous(), group=h.group)
        dw = x.T @ full_grad
        dx = full_grad @ weight_kn.T
        return dx, dw.T, None


class ResidualNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, projected, residual, weight, eps, targets=None):
        ctx.eps = eps
        rows, hidden = residual.shape
        if targets is None:
            combined, normed = torch.empty_like(residual), torch.empty_like(residual)
        else:
            combined, normed = targets[1].detach(), targets[0].detach()
        ar_residual_rmsnorm_kernel(rows, hidden, eps=ctx.eps)(
            projected.contiguous(),
            residual,
            weight,
            combined,
            normed,
        )
        ctx.save_for_backward(combined, weight)
        return combined, normed

    @staticmethod
    def backward(ctx, grad_combined, grad_normed):
        residual, weight = ctx.saved_tensors
        rows, hidden = residual.shape
        dx = torch.empty_like(residual)
        partial = torch.empty((rows, hidden), dtype=torch.float32, device=residual.device)
        ar_residual_rmsnorm_backward_kernel(rows, hidden, eps=ctx.eps)(
            residual,
            weight,
            grad_normed.contiguous(),
            grad_combined.contiguous(),
            dx,
            partial,
        )
        return (dx, dx, partial.sum(dim=0).to(weight.dtype), None, None)[:len(ctx.needs_input_grad)]
