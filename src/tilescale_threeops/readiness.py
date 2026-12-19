"""Operator-independent reset-to-generation readiness transformation.

Freshness comes from an absolute counter target. Buffer reuse still requires
an invocation-end rendezvous; removing that rendezvous is not licensed.
These contracts do not prove GPU scheduling or cross-stream progress, and do
not license removing an invocation-entry rendezvous in the training adapter.
"""

from dataclasses import dataclass
from dataclasses import asdict
from hashlib import sha256
import itertools
import json


@dataclass(frozen=True)
class CounterContract:
    increments_per_invocation: int
    regions: int
    end_quiescent: bool
    deterministic_publishers: bool = True
    bits: int = 32

    def certificate(self):
        if (type(self.increments_per_invocation) is not int or self.increments_per_invocation <= 0
                or type(self.regions) is not int or self.regions <= 0
                or not self.end_quiescent or not self.deterministic_publishers or self.bits != 32):
            raise ValueError("monotone readiness requires deterministic publication and safe inter-invocation reuse")
        return {"target": "invocation * increments_per_invocation", "initial_counter": 0,
                "per_invocation_reset": False, "end_rendezvous": "retained",
                "scope": "counter freshness and buffer-lifetime argument under the atom memory-order contracts"}


class CounterEpoch:
    def __init__(self, contract):
        contract.certificate()
        self.contract = contract
        self.invocation = 0

    def next(self):
        target = (self.invocation + 1) * self.contract.increments_per_invocation
        if target > (1 << self.contract.bits) - 1:
            raise RuntimeError("readiness counter requires a quiescent reset before uint32 wrap")
        self.invocation += 1
        return target


@dataclass(frozen=True)
class CounterSite:
    contract: CounterContract
    removed_prepare_launches: int
    added_finish_launches: int


@dataclass(frozen=True)
class InitializationSite:
    gate: str
    last_reader_ordered: bool
    gate_dominates_writers: bool
    retained_by_backward: bool

    def certificate(self):
        if not self.last_reader_ordered or not self.gate_dominates_writers or self.retained_by_backward:
            raise ValueError("initialization movement violates a scratch lifetime or a remote writer dependency")
        return {"move": "before dominating completion gate", "local_last_reader": "ordered before clear",
                "remote_writers": "ordered after every rank crosses the gate", "backward_scratch_readers": False}


@dataclass(frozen=True)
class LifecycleProgram:
    counters: tuple[tuple[str, str], ...]
    initialization: tuple[tuple[str, str], ...]
    removed_launches: int

    @property
    def key(self):
        return sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


def synthesize_lifecycle(counters, initialization):
    """Compose legal lifecycle rewrites without inspecting site/operator names.

    These are human-defined rewrites with explicit contracts. New candidate
    schedules are synthesized; the rules themselves are not machine-invented.
    """
    names = sorted(counters)
    domains = []
    for name in names:
        try:
            counters[name].contract.certificate()
            domains.append(("reset", "monotone"))
        except ValueError:
            domains.append(("reset",))
    programs = []
    for modes in itertools.product(*domains):
        policy = dict(zip(names, modes))
        initialization_names = sorted(initialization)
        choices = []
        for name in initialization_names:
            site = initialization[name]
            try:
                site.certificate()
                eligible = site.gate in policy and policy[site.gate] == "monotone"
            except ValueError:
                eligible = False
            choices.append(("at_writer", "before_gate") if eligible else ("at_writer",))
        for placements in itertools.product(*choices):
            removed = sum(counters[name].removed_prepare_launches - counters[name].added_finish_launches
                          for name in names if policy[name] == "monotone")
            removed += sum(placement == "before_gate" for placement in placements)
            programs.append(LifecycleProgram(tuple(zip(names, modes)), tuple(zip(initialization_names, placements)), removed))
    return sorted(programs, key=lambda item: (-item.removed_launches, item.key))
