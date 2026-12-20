// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

//! Logical tensor allocation during graph lowering.
//!
//! This maps inferred graph values to tensor ids and records which tensors the
//! compiled program owns. It deliberately knows nothing about executable
//! liveness or physical reuse: `workspace.zig` handles those concerns after all
//! steps have been emitted.

const std = @import("std");
const types = @import("../../backend/types.zig");
const manager_mod = @import("../../storage/manager.zig");

pub const TensorId = manager_mod.TensorId;

pub const Error = error{ InvalidArgument, OutOfMemory } || manager_mod.StorageError;

pub const Context = struct {
    allocator: std.mem.Allocator,
    mgr: *manager_mod.StorageManager,
    /// The device this program targets, part of a derived weight's identity.
    device: manager_mod.DeviceRef,
    value_tensor: []TensorId,
    value_has_tensor: []bool,
    /// Per value: bound to a weight whose bytes are fixed for the program's
    /// lifetime. The compiler repacks those once instead of on every run.
    value_is_param: []const bool,
    /// Per value: the one loop starting from it may change it in place
    /// (`loop_carries.zig`).
    value_carries_in_place: []const bool,
    owned_tensors: *std.ArrayList(TensorId),
    /// Tensors for values fixed at compile time, made in the root store.
    constant_tensors: *std.ArrayList(TensorId),

    pub fn allocTensor(self: *Context, dtype: types.DType, shape: []const usize) Error!TensorId {
        const tid = try self.mgr.createTensorMetadata(dtype, shape, .{});
        self.owned_tensors.append(self.allocator, tid) catch {
            self.mgr.releaseTensorData(tid) catch {};
            return error.OutOfMemory;
        };
        return tid;
    }

    /// A tensor for a value the compiler computes once: it is never written at run
    /// time, so it lives with the weights in the root store, shared by every run.
    pub fn constantValueTensor(self: *Context, value_index: usize, dtype: types.DType, shape: []const usize) Error!TensorId {
        if (value_index >= self.value_tensor.len or value_index >= self.value_has_tensor.len) return error.InvalidArgument;
        if (self.value_has_tensor[value_index]) return error.InvalidArgument;
        const weights = self.mgr.root();
        const tid = try weights.createTensor(dtype, shape, .{});
        self.constant_tensors.append(self.allocator, tid) catch {
            weights.releaseTensorData(tid) catch {};
            return error.OutOfMemory;
        };
        self.value_tensor[value_index] = tid;
        self.value_has_tensor[value_index] = true;
        return tid;
    }

    pub fn ensureValueTensor(self: *Context, value_index: usize, dtype: types.DType, shape: []const usize) Error!TensorId {
        if (value_index >= self.value_tensor.len or value_index >= self.value_has_tensor.len) return error.InvalidArgument;
        if (self.value_has_tensor[value_index]) return self.value_tensor[value_index];

        const tid = try self.allocTensor(dtype, shape);
        self.value_tensor[value_index] = tid;
        self.value_has_tensor[value_index] = true;
        return tid;
    }

    pub fn tensorForValue(self: *const Context, value_index: usize) Error!TensorId {
        if (value_index >= self.value_tensor.len or !self.value_has_tensor[value_index]) return error.InvalidArgument;
        return self.value_tensor[value_index];
    }
};
