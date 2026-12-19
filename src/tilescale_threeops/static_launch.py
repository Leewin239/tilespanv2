"""Guarded specialization of a static explicit-output kernel invocation ABI.

The first call uses the normal backend validation. Every subsequent call
checks tensor geometry, strides, dtype and device, scalar types/ranges, and
the current CUDA device. Tensor addresses and the stream are refreshed on
every invocation. Cython reuses ctypes cells; TVM FFI reuses native tensor
views only for declared stable pool buffers, rebinding changed addresses.
No tensor contents, readiness epochs, operator labels or streams are cached.
"""

import ctypes
from threading import Lock
from weakref import WeakSet


_instances = WeakSet()
_SCALARS = {
    "bool": (ctypes.c_bool, bool, 0, 1),
    "int32": (ctypes.c_int32, int, -(2**31), 2**31 - 1),
    "uint32": (ctypes.c_uint32, int, 0, 2**32 - 1),
    "int64": (ctypes.c_int64, int, -(2**63), 2**63 - 1),
    "uint64": (ctypes.c_uint64, int, 0, 2**64 - 1),
}


def tensor_contract(tensor):
    return tensor.shape, tensor.stride(), tensor.dtype, tensor.device


class StaticLaunch:
    def __init__(self, kernel, *, tensor_type, current_device, current_stream, label="", stable_tensors=(), ffi=None):
        self.kernel = kernel
        self.tensor_type = tensor_type
        self.current_device = current_device
        self.current_stream = current_stream
        self.label = label
        self.regular_calls = self.fast_calls = self.guard_failures = 0
        self._cells = None
        self._bound = False
        self._lock = Lock()
        self.reason = None
        self.backend = getattr(kernel, "execution_backend", None)
        adapter = getattr(kernel, "adapter", None)
        if self.backend not in ("cython", "tvm_ffi"):
            self.reason = f"unsupported backend {self.backend}"
        elif adapter.result_idx or adapter.dynamic_symbolic_map:
            self.reason = "requires static tensors, explicit outputs and no raw pointer arguments"
        else:
            function = adapter.prim_func
            self._kinds = []
            for parameter in function.params:
                if parameter in function.buffer_map:
                    self._kinds.append("tensor")
                elif str(parameter.dtype) in _SCALARS:
                    self._kinds.append(str(parameter.dtype))
                else:
                    self.reason = f"unsupported scalar ABI {parameter.dtype}"
                    break
            if self.reason is None:
                if self.backend == "cython":
                    self._lib = adapter.lib
                    self._lib.get_last_error.restype = ctypes.c_char_p
                else:
                    if ffi is None:
                        import tvm_ffi as ffi
                    self._ffi, self._executable = ffi, adapter.executable
                    self._stable = {id(value): value for value in stable_tensors}
                    self._views = {}
                    self._arguments = [None] * len(self._kinds)
        self.supported = self.reason is None
        _instances.add(self)

    def __getattr__(self, name):
        return getattr(self.kernel, name)

    def _guard(self, arguments, binding=False):
        if len(arguments) != len(self._kinds):
            raise ValueError("static launch argument count changed")
        contracts = []
        device = self.current_device()
        if not binding and device != self._device:
            raise ValueError("static launch CUDA device changed")
        for index, (kind, value) in enumerate(zip(self._kinds, arguments)):
            if kind == "tensor":
                if not isinstance(value, self.tensor_type):
                    raise ValueError(f"static launch argument {index} is not a tensor")
                contract = tensor_contract(value)
                if not binding and contract != self._contracts[index]:
                    raise ValueError(f"static launch tensor contract changed at argument {index}")
                contracts.append(contract)
            else:
                _, scalar_type, low, high = _SCALARS[kind]
                if type(value) is not scalar_type or not low <= value <= high:
                    raise ValueError(f"static launch scalar type/range changed at argument {index}")
                contracts.append(None)
        return device, contracts

    def __call__(self, *arguments, **keywords):
        with self._lock:
            return self._invoke(arguments, keywords)

    def _invoke(self, arguments, keywords):
        if not self.supported or keywords:
            self.regular_calls += 1
            return self.kernel(*arguments, **keywords)
        try:
            device, contracts = self._guard(arguments, binding=not self._bound)
        except ValueError:
            self.guard_failures += 1
            raise
        if not self._bound:
            # Do not bind a descriptor until the normal backend accepts the ABI.
            result = self.kernel(*arguments)
            self.regular_calls += 1
            self._device, self._contracts = device, contracts
            if self.backend == "cython":
                self._cells = [ctypes.c_void_p() if kind == "tensor" else _SCALARS[kind][0]()
                               for kind in self._kinds] + [ctypes.c_void_p()]
            else:
                self._ffi_device = self._ffi.device(f"cuda:{device}")
            self._bound = True
            return result
        if self.backend == "tvm_ffi":
            # Retain only declared pool buffers. Dynamic activations/weights
            # keep their normal Torch conversion and are released after call.
            with self._ffi.use_raw_stream(self._ffi_device, self.current_stream()):
                try:
                    for index, (kind, value) in enumerate(zip(self._kinds, arguments)):
                        if kind == "tensor" and id(value) in self._stable:
                            pointer = value.data_ptr()
                            cached = self._views.get(index)
                            if cached is None or cached[0] != pointer:
                                cached = pointer, self._ffi.from_dlpack(value)
                                self._views[index] = cached
                            self._arguments[index] = cached[1]
                        else:
                            self._arguments[index] = value
                    self._executable(*self._arguments)
                finally:
                    self._arguments[:] = [None] * len(self._arguments)
            self.fast_calls += 1
            return []
        for kind, cell, value in zip(self._kinds, self._cells, arguments):
            cell.value = value.data_ptr() if kind == "tensor" else value
        self._cells[-1].value = self.current_stream()
        result = self._lib.call(*self._cells)
        if result:
            message = self._lib.get_last_error()
            raise RuntimeError(f"static kernel launch failed: {message.decode() if message else result}")
        self.fast_calls += 1
        return []

    def evidence(self):
        return {"label": self.label, "supported": self.supported, "reason": self.reason,
                "backend": self.backend,
                "regular_calls": self.regular_calls, "fast_calls": self.fast_calls,
                "guard_failures": self.guard_failures}


def evidence():
    return sorted((item.evidence() for item in _instances), key=lambda item: item["label"])
