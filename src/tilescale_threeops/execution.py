"""Per-model choice. Change only between completed optimizer steps."""
from dataclasses import dataclass
from random import Random

@dataclass(frozen=True)
class Policy:
    native_projection: bool = False
    overlap_dx: bool = False
    fused_qkv: bool = False
    joined: bool = False

POLICIES = {"join":Policy(False,False,True,True), "joinproj":Policy(True,False,True,True),
            "span":Policy(), "proj":Policy(True), "dx":Policy(False,True),
            "both":Policy(True,True), "qkv":Policy(False,False,True),
            "qdx":Policy(False,True,True), "qproj":Policy(True,False,True), "all":Policy(True,True,True)}

def schedule(modes, steps, seed):
    if not modes or len(set(modes))!=len(modes) or steps%len(modes):
        raise ValueError("Need complete blocks of distinct paths")
    rng=Random(seed)
    result=[]
    for _ in range(steps//len(modes)):
        block=list(modes)
        rng.shuffle(block)
        result.extend(block)
    return result

class Execution:
    def __init__(self, name="span", enable_qkv=False):
        self.enable_qkv=enable_qkv or POLICIES[name].fused_qkv
        self.select(name)
        self.direct_calls=0
        self.native_calls=0
        self.scatter_calls=0
        self.qkv_calls=0

    def select(self, name):
        self.policy=POLICIES[name]
        self.name=name
