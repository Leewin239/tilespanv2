"""Opt-in H100 MLP policies. Absence of 'lifecycle' keeps the v7 paths."""
from dataclasses import asdict, dataclass
from itertools import product


@dataclass(frozen=True)
class Lifecycle:
    native_fc1: bool = True
    native_fc2: bool = True
    delivery: str = "reference"
    backward: str = "packed"

    @classmethod
    def parse(cls, payload):
        if "lifecycle" not in payload:
            return None
        settings = payload["lifecycle"]
        if not isinstance(settings, dict) or set(settings) != set(cls.__annotations__):
            raise ValueError("provide the complete lifecycle policy")
        policy = cls(**settings)
        if any(type(b) is not bool for b in (policy.native_fc1, policy.native_fc2)):
            raise ValueError("layout flags must be boolean")
        if policy.backward not in ("packed", "split"):
            raise ValueError("unknown SwiGLU backward implementation")
        if policy.delivery not in ("reference", "local_copy", "clone", "regather"):
            raise ValueError("unknown X delivery")
        if ("gathered_input" in payload.get("retained_values", [])) != (policy.delivery != "regather"):
            raise ValueError("X retention and delivery disagree")
        if (any(payload.get(k) for k in ("plans", "programs", "readiness", "early_initialize",
                                         "overlap_backward", "overlap_gradient_gather"))
                or payload.get("launch_policy", "regular") != "regular"):
            raise ValueError("lifecycle uses reset-based kernels and serial backward")
        return policy


def candidates(base):
    """Generate comparable policies for the existing audited training selector."""
    for x, z, a in product((0, 1), repeat=3):
        keep = [name for name, bit in zip(("gathered_input", "gate_up", "activation"), (x, z, a)) if bit]
        for graph in (False, True):
            variants = {"native": Lifecycle(delivery="reference" if x else "regather")}
            if x and z and a:
                variants.update(upstream=Lifecycle(False, False), fc1=Lifecycle(True, False),
                                fc2=Lifecycle(False, True), split=Lifecycle(backward="split"),
                                clone=Lifecycle(delivery="clone"), local=Lifecycle(delivery="local_copy"))
            for label, policy in variants.items():
                name = f"{label}_{x}{z}{a}_{'graph' if graph else 'eager'}"
                yield dict(base, name=name, retained_values=keep, lifecycle=asdict(policy),
                           forward_graph=graph, overlap_backward=False, overlap_gradient_gather=False,
                           fuse_residual_norm=True, alias_outputs=["ar"])
