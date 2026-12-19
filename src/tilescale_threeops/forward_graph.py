"""Capture fixed-shape forward task groups with explicit input ownership."""

import torch
import torch.distributed as dist

from .component_timing import begin, finish


def signature(value):
    return tuple(value.shape), tuple(value.stride()), value.dtype, value.device


cpu_group = None

def quiesce(owner):
    """Drain native collectives before entering a captured-task boundary."""
    torch.cuda.synchronize()
    global cpu_group
    if cpu_group is None:cpu_group=dist.new_group(backend="gloo")
    dist.barrier(group=cpu_group)
    torch.cuda.synchronize()


class ForwardGraph:
    def __init__(self, owner, operation, function, inputs, dynamic):
        self.owner, self.operation = owner, operation
        self.dynamic = frozenset(dynamic)
        self.signatures = tuple(signature(value) for value in inputs)
        self.inputs = tuple(value.detach().clone() if index in self.dynamic else value
                            for index, value in enumerate(inputs))
        if operation == "joined" and "ag" in owner.forward_graphs:
            # Only one forward can be outstanding. Share v11 input storage during A/B runs.
            ag = owner.forward_graphs["ag"]
            self.inputs = (ag.inputs[0], inputs[1])
        self.fixed_pointers = tuple(value.data_ptr() for value in inputs)
        self.calls = 0
        quiesce(owner)
        if owner.rank == 0:
            print(f"TILESPAN_GRAPH_BUILD layer={owner.layer_number} op={operation} phase=warmup", flush=True)
        stream = torch.cuda.Stream()
        current = torch.cuda.current_stream()
        stream.wait_stream(current)
        owner.capturing_forward = True
        try:
            for _ in range(2):
                with torch.cuda.stream(stream):
                    function(*self.inputs)
                quiesce(owner)
            current.wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                result = function(*self.inputs)
            self.outputs = result if isinstance(result, tuple) else (result,)
            self.is_tuple = isinstance(result, tuple)
        finally:
            owner.capturing_forward = False
        current.wait_stream(stream)
        if owner.rank == 0:
            print(f"TILESPAN_GRAPH_BUILD layer={owner.layer_number} op={operation} phase=ready", flush=True)

    def compatible(self, inputs):
        if tuple(signature(value) for value in inputs) != self.signatures:
            raise ValueError("forward graph input geometry changed")
        return all(index in self.dynamic or value.data_ptr() == self.fixed_pointers[index]
                   for index, value in enumerate(inputs))

    def run(self, inputs):
        ticket = begin(self.owner, self.operation)
        for index in self.dynamic:
            if self.inputs[index].data_ptr() != inputs[index].data_ptr():
                self.inputs[index].copy_(inputs[index])
        self.graph.replay()
        self.calls += 1
        finish(ticket)
        # Return new tensor objects so the cache never owns an autograd node
        # attached by the surrounding custom Function.
        outputs = tuple(value.detach() for value in self.outputs)
        return outputs if self.is_tuple else outputs[0]


def execute(owner, operation, function, inputs, dynamic):
    cached = owner.forward_graphs.get(operation)
    if cached is None or not cached.compatible(inputs):
        cached = ForwardGraph(owner, operation, function, inputs, dynamic)
        owner.forward_graphs[operation] = cached
        quiesce(owner)
    return cached.run(inputs)
