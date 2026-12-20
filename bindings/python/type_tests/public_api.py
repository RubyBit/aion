"""Static contract tests; this module is checked by Pyright, not executed."""
from typing import assert_type

import numpy as np

from aion import AionDType, Builder, Context, Model, Session, Tensor, TensorRef, float16, int32
from aion.tensor import TensorData
from aion.types import NDArray
from aion._ffi import ContextHandle, ModelHandle, SessionHandle, TensorHandle


ctx = Context(thread_count=1)
assert_type(ctx.ptr, ContextHandle)

builder = Builder(ctx)
value = builder.input((2, 3), dtype=int32)
assert_type(value, TensorRef)
assert_type(value.shape, tuple[int, ...])
assert_type(value.dtype, AionDType)
weight = builder.param(np.ones((2, 3), np.float16), "w", dtype=float16)
assert_type(weight, TensorRef)
assert_type(builder.param([[1, 2, 3]]), TensorRef)

model = builder.compile({"output": value})
assert_type(model, Model)
assert_type(model.ptr, ModelHandle)
assert_type(model.input_names(), list[str])
assert_type(model.output_names(), list[str])

session = model.session()
assert_type(session, Session)
assert_type(session.ptr, SessionHandle)
assert_type(session.model, Model)
assert_type(session.run(), dict[str, NDArray])
assert_type(session.set_state("s", [[0.0]]), None)
assert_type(session.position, int)

tensor = session.output_tensor("output")
assert_type(tensor, Tensor)
assert_type(tensor.ptr, TensorHandle)
assert_type(tensor.shape, tuple[int, ...])
assert_type(tensor.dtype, AionDType)
assert_type(tensor.tolist(), TensorData)
assert_type(tensor.item(), int | float)
assert_type(tensor.numpy(), NDArray)
