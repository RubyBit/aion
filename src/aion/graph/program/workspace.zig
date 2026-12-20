//! Physical workspace planning for a lowered executable program.
//!
//! The graph compiler owns logical tensors and emits steps. This module begins
//! after lowering: it derives tensor lifetimes from those steps, assigns
//! non-overlapping logical tensors to capacity-sized physical slots, validates
//! the alias plan, and materializes the plan at the chosen placement.

const std = @import("std");
const env = @import("../../env.zig");
const executable = @import("../../runtime/executable.zig");
const device_memory = @import("../../runtime/device_memory.zig");
const manager_mod = @import("../../storage/manager.zig");
const alias_views = @import("../opt/alias_views.zig");

const StorageManager = manager_mod.StorageManager;
const TensorId = manager_mod.TensorId;
const Program = executable.ExecutableProgram;
const PlacedStep = executable.PlacedStep;

pub const PlanError = error{ InvalidArgument, OutOfMemory };

const Interval = struct {
    id: TensorId,
    first: usize = std.math.maxInt(usize),
    last: usize = 0,
    seen: bool = false,
    reusable: bool = true,
    preserve_contents: bool = false,
    /// Null is the enclosing program; a block id names one replayable Loop body.
    /// An interval observed in two domains becomes non-reusable.
    domain: ?executable.BlockId = null,
    domain_set: bool = false,
};

const PendingSlot = struct {
    owner: TensorId,
    members: std.ArrayList(TensorId) = .empty,
    bytes: usize,
    last_end: usize,
    placement: executable.Placement,
    reusable: bool,
    preserve_contents: bool,
    domain: ?executable.BlockId,
};

/// Assign compiler-owned logical tensors to physical slots after lowering and
/// placement. Reuse is capacity-based inside one execution domain. Every Loop
/// body is a separate domain because its static step order is replayed at run
/// time and therefore cannot be flattened into the enclosing interval line.
/// The executable remains expressed in logical tensor IDs; StorageManager
/// resolves each ID to the canonical backing chosen here.
pub fn plan(
    allocator: std.mem.Allocator,
    mgr: *StorageManager,
    prog: *Program,
    owned: []const TensorId,
    /// destination -> source pairs from `alias_views.elide`. Each
    /// destination borrows the source's backing instead of getting a slot, because
    /// the copy that would have filled it was removed as a no-op.
    alias: *const alias_views.AliasMap,
) PlanError!void {
    if (owned.len == 0) return;

    var by_id: std.AutoHashMap(TensorId, usize) = .init(allocator);
    defer by_id.deinit();
    const intervals = allocator.alloc(Interval, owned.len) catch return error.OutOfMemory;
    defer allocator.free(intervals);
    for (owned, 0..) |id, i| {
        const preserve_contents = mgr.tensorHasBacking(id) catch return error.InvalidArgument;
        intervals[i] = .{
            .id = id,
            .reusable = !preserve_contents,
            .preserve_contents = preserve_contents,
        };
        mgr.markWorkspaceTensor(id) catch return error.InvalidArgument;
        by_id.put(id, i) catch return error.OutOfMemory;
    }

    const Liveness = struct {
        prog: *Program,
        by_id: *const std.AutoHashMap(TensorId, usize),
        intervals: []Interval,
        visiting: []bool,
        tick: usize = 0,
        domain: ?executable.BlockId = null,

        fn exclude(self: *@This(), id: TensorId) void {
            if (self.by_id.get(id)) |i| self.intervals[i].reusable = false;
        }

        fn visitBlock(self: *@This(), block_id: executable.BlockId, loop_domain: bool) PlanError!void {
            const i: usize = @intCast(block_id);
            if (i >= self.prog.blocks.len or self.visiting[i]) return error.InvalidArgument;
            self.visiting[i] = true;
            defer self.visiting[i] = false;
            const outer_domain = self.domain;
            if (loop_domain) self.domain = block_id;
            defer self.domain = outer_domain;
            try self.visitSteps(self.prog.blocks[i].steps);
        }

        fn observeDomain(self: *@This(), interval: *Interval) void {
            if (!interval.domain_set) {
                interval.domain = self.domain;
                interval.domain_set = true;
            } else if (interval.domain != self.domain) {
                // A value crossing a loop-region boundary is persistent state or
                // an outer capture, not reusable scratch within either domain.
                interval.reusable = false;
            }
        }

        fn visitSteps(self: *@This(), steps: []PlacedStep) PlanError!void {
            for (steps) |*placed_const| {
                const placed = @constCast(placed_const);
                switch (placed.op) {
                    .If => |s| {
                        try self.visitBlock(s.then_block, false);
                        try self.visitBlock(s.else_block, false);
                        const n: usize = @intCast(s.output_count);
                        for (s.outputs[0..n]) |id| self.exclude(id);
                        for (s.then_outputs[0..n]) |id| self.exclude(id);
                        for (s.else_outputs[0..n]) |id| self.exclude(id);
                    },
                    .Loop => |s| {
                        try self.visitBlock(s.body_block, true);
                        const n: usize = @intCast(s.carried_count);
                        for (s.carried[0..n]) |id| self.exclude(id);
                        for (s.body_carried_outputs[0..n]) |id| self.exclude(id);
                    },
                    else => {},
                }

                const uses = executable.tensorUses(&placed.op);
                for (uses.slice()) |use| {
                    const i = self.by_id.get(use.id.*) orelse continue;
                    const interval = &self.intervals[i];
                    self.observeDomain(interval);
                    if (!interval.seen) {
                        interval.first = self.tick;
                        interval.seen = true;
                    }
                    // Reuse is safe only when the new lifetime begins with a
                    // complete write. First-read values need their own backing.
                    if (interval.first == self.tick and use.access != .write) interval.reusable = false;
                    interval.last = self.tick;
                }
                self.tick += 1;
            }
        }
    };

    const visiting = allocator.alloc(bool, prog.blocks.len) catch return error.OutOfMemory;
    defer allocator.free(visiting);
    @memset(visiting, false);
    var liveness: Liveness = .{ .prog = prog, .by_id = &by_id, .intervals = intervals, .visiting = visiting };
    try liveness.visitSteps(prog.steps);

    // Outputs outlive execution and therefore always own dedicated slots.
    for (prog.outputs) |id| {
        if (by_id.get(id)) |i| {
            intervals[i].reusable = false;
            if (!intervals[i].seen) {
                intervals[i].seen = true;
                intervals[i].first = 0;
                intervals[i].last = liveness.tick;
            }
        }
    }

    // An aliased destination owns no bytes: it reads the ones its source (the root
    // of any chain of views, `alias_views.elide` resolves it) produced, until its own
    // last use. So the source's lifetime spans every destination's, and from then on
    // it is an ordinary lifetime: it may take a slot that is free before it starts,
    // and hands its slot on once the last destination is done. Extending it is what
    // keeps a later tensor from overwriting bytes a destination is still reading.
    {
        var it = alias.iterator();
        while (it.next()) |entry| {
            const dst_i = by_id.get(entry.key_ptr.*) orelse continue;
            const src_i = by_id.get(entry.value_ptr.*) orelse continue;
            const dst = intervals[dst_i];
            if (dst.seen) {
                const src = &intervals[src_i];
                src.first = if (src.seen) @min(src.first, dst.first) else dst.first;
                src.last = @max(src.last, dst.last);
                src.seen = true;
                // The source now lives wherever a destination is read: a lifetime seen
                // in two domains (the program and a loop body) cannot be flattened
                // onto one timeline, so it keeps a slot of its own (see `observeDomain`).
                if (dst.domain_set) {
                    if (!src.domain_set) {
                        src.domain = dst.domain;
                        src.domain_set = true;
                    } else if (src.domain != dst.domain) src.reusable = false;
                }
            }
            // The destination owns nothing; skip it in slot assignment below.
            intervals[dst_i].seen = false;
        }
    }

    std.mem.sort(Interval, intervals, {}, struct {
        fn lessThan(_: void, a: Interval, b: Interval) bool {
            if (a.first != b.first) return a.first < b.first;
            return a.id < b.id;
        }
    }.lessThan);

    var slots: std.ArrayList(PendingSlot) = .empty;
    defer {
        for (slots.items) |*slot| {
            slot.members.deinit(allocator);
        }
        slots.deinit(allocator);
    }

    for (intervals) |interval| {
        if (!interval.seen) {
            mgr.releaseTensorData(interval.id) catch {};
            continue;
        }
        const placement = prog.placementOf(interval.id) orelse prog.target;
        const bytes = mgr.tensorLogicalBackingBytes(interval.id) catch return error.InvalidArgument;

        var reusable_slot: ?usize = null;
        var best_growth: usize = std.math.maxInt(usize);
        if (interval.reusable) {
            for (slots.items, 0..) |slot, i| {
                if (!slot.reusable or slot.last_end >= interval.first or !slot.placement.eql(placement)) continue;
                if (slot.domain != interval.domain) continue;

                const growth: usize = if (bytes > slot.bytes) bytes - slot.bytes else 0;
                if (growth < best_growth) {
                    reusable_slot = i;
                    best_growth = growth;
                }
            }
        }

        if (reusable_slot) |slot_index| {
            const slot = &slots.items[slot_index];
            slot.members.append(allocator, interval.id) catch return error.OutOfMemory;
            slot.bytes = @max(slot.bytes, bytes);
            slot.last_end = interval.last;
        } else {
            var slot: PendingSlot = .{
                .owner = interval.id,
                .bytes = bytes,
                .last_end = interval.last,
                .placement = placement,
                .reusable = interval.reusable,
                .preserve_contents = interval.preserve_contents,
                .domain = interval.domain,
            };
            slot.members.append(allocator, interval.id) catch return error.OutOfMemory;
            slots.append(allocator, slot) catch return error.OutOfMemory;
        }
    }

    // Join each aliased destination to the slot that holds its source, as an ordinary
    // extra member. That reuses the existing member machinery — the loop below aliases
    // every non-owner member to the owner and `validateAliases` sees it — instead of
    // bolting on a second aliasing path.
    {
        var it = alias.iterator();
        while (it.next()) |entry| {
            const dst_id = entry.key_ptr.*;
            const src_id = entry.value_ptr.*;
            const slot_index = blk: {
                for (slots.items, 0..) |slot, i| {
                    for (slot.members.items) |member| if (member == src_id) break :blk i;
                }
                // The source never got a slot (not compiler workspace, or unused).
                // Leaving the destination unaliased would leave it with no bytes, and
                // its copy is already gone, so this must not happen.
                return error.InvalidArgument;
            };
            const slot = &slots.items[slot_index];
            slot.members.append(allocator, dst_id) catch return error.OutOfMemory;
            slot.bytes = @max(slot.bytes, mgr.tensorLogicalBackingBytes(dst_id) catch return error.InvalidArgument);
        }
    }

    const final = allocator.alloc(executable.WorkspaceSlot, slots.items.len) catch return error.OutOfMemory;
    var built: usize = 0;
    errdefer {
        for (final[0..built]) |slot| allocator.free(slot.members);
        allocator.free(final);
    }
    var workspace_bytes: usize = 0;
    for (slots.items, 0..) |*slot, i| {
        for (slot.members.items[1..]) |id| mgr.aliasTensorBacking(id, slot.owner) catch return error.InvalidArgument;
        // A slot the program keeps on the host gets its bytes now. One placed on a
        // device gets them there when the program is materialized
        // (`materializePlacements`), with no host copy made and zeroed first -- unless
        // its current contents must survive, which materializing moves over.
        if (slot.placement.kind == .cpu or slot.preserve_contents) {
            mgr.reserveHostBacking(slot.owner, slot.bytes) catch |e| return switch (e) {
                error.OutOfMemory => error.OutOfMemory,
                else => error.InvalidArgument,
            };
        }
        workspace_bytes = std.math.add(usize, workspace_bytes, slot.bytes) catch return error.InvalidArgument;

        const members = allocator.dupe(TensorId, slot.members.items) catch return error.OutOfMemory;
        errdefer allocator.free(members);
        final[i] = .{
            .owner = slot.owner,
            .members = members,
            .bytes = slot.bytes,
            .placement = slot.placement,
            .preserve_contents = slot.preserve_contents,
        };
        built += 1;
    }
    prog.workspace_slots = final;
    prog.workspace_bytes = workspace_bytes;

    if (env.flagEnabled("AION_TRACE")) {
        std.debug.print(
            "[aion][workspace] logical={d} slots={d} bytes={d}\n",
            .{ owned.len, final.len, workspace_bytes },
        );
    }
    try validateAliases(mgr, prog);
}

/// Give every workspace slot of `prog` host bytes, so the program can run on the host
/// whatever its target placed: a CPU reference of a device program, say. The planner
/// only backs host-placed slots itself (a device slot gets its bytes on the device,
/// in `materializePlacements`), so this is the host side of that same step.
pub fn materializeOnHost(mgr: *StorageManager, prog: *const Program) manager_mod.StorageError!void {
    for (prog.workspace_slots) |slot| try mgr.reserveHostBacking(slot.owner, slot.bytes);
}

/// Materialize a compiler-planned program at its declared placement. Workspace
/// slots are created first; all remaining placed tensors are migrated normally.
pub fn materializePlacements(
    mgr: *StorageManager,
    prog: *const Program,
    target: manager_mod.DeviceRef,
    dev: device_memory.DeviceMemory,
) manager_mod.StorageError!void {
    for (prog.workspace_slots) |slot| {
        const slot_target: manager_mod.DeviceRef = if (slot.placement.kind == .cpu) .{} else target;
        try mgr.materializeWorkspaceSlot(
            slot.owner,
            slot_target,
            if (slot_target.kind == .cpu) null else dev,
            slot.bytes,
            slot.preserve_contents,
        );
    }
    if (target.kind == .cpu) return;

    for (prog.tensor_placements) |entry| {
        if (entry.placement.kind == .cpu) continue;
        // A session's inputs and state are placed by the session, for each run.
        if (manager_mod.IdRange.of(entry.id) == .session) continue;
        const tensor = try mgr.getConst(entry.id);
        if ((try mgr.tensorDevice(entry.id)).eql(target)) continue;
        if (tensor.backing_owner != null) continue;
        if (!try mgr.tensorHasBacking(entry.id)) return error.InvalidArgument;

        try mgr.moveTensor(entry.id, target, dev);
    }
}

fn validateAliases(mgr: *const StorageManager, prog: *Program) PlanError!void {
    const Validate = struct {
        fn steps(store: *const StorageManager, list: []PlacedStep) PlanError!void {
            for (list) |*placed_const| {
                const placed = @constCast(placed_const);
                const uses = executable.tensorUses(&placed.op);
                for (uses.slice(), 0..) |a, i| {
                    const a_backing = store.physicalBackingId(a.id.*) catch return error.InvalidArgument;
                    for (uses.slice()[0..i]) |b| {
                        if (a.id.* == b.id.*) continue;
                        const b_backing = store.physicalBackingId(b.id.*) catch return error.InvalidArgument;
                        if (a_backing == b_backing) return error.InvalidArgument;
                    }
                }
            }
        }
    };
    try Validate.steps(mgr, prog.steps);
    for (prog.blocks) |block| try Validate.steps(mgr, block.steps);
}

test "workspace planner grows capacity for disjoint lifetimes in one domain" {
    const allocator = std.testing.allocator;
    var mgr = StorageManager.init(allocator);
    defer mgr.deinit();

    const input = try mgr.createTensor(.f32, &.{4}, .{});
    const a = try mgr.createTensor(.f32, &.{4}, .{});
    const c = try mgr.createTensor(.f32, &.{100}, .{});
    const b = try mgr.createTensor(.f32, &.{4}, .{});
    const out = try mgr.createTensor(.f32, &.{4}, .{});
    const owned = [_]TensorId{ a, c, b, out };
    for (owned) |id| try mgr.releaseTensorData(id);

    var steps = [_]PlacedStep{
        .{ .op = .{ .Unary = .{ .op = .relu, .out = a, .a = input } } },
        .{ .op = .{ .Unary = .{ .op = .relu, .out = c, .a = a } } },
        .{ .op = .{ .Unary = .{ .op = .relu, .out = b, .a = input } } },
        .{ .op = .{ .Unary = .{ .op = .relu, .out = out, .a = b } } },
    };
    var outputs = [_]TensorId{out};
    var placements = [_]executable.TensorPlacement{
        .{ .id = input, .placement = .{} },
        .{ .id = a, .placement = .{} },
        .{ .id = c, .placement = .{} },
        .{ .id = b, .placement = .{} },
        .{ .id = out, .placement = .{} },
    };
    var prog: Program = .{
        .allocator = allocator,
        .steps = &steps,
        .outputs = &outputs,
        .tensor_placements = &placements,
    };
    defer {
        for (prog.workspace_slots) |slot| {
            allocator.free(slot.members);
        }
        allocator.free(prog.workspace_slots);
    }

    var no_alias: alias_views.AliasMap = .init(allocator);
    defer no_alias.deinit();
    try plan(allocator, &mgr, &prog, &owned, &no_alias);
    try std.testing.expectEqual(@as(usize, 3), prog.workspace_slots.len);
    try std.testing.expect((try mgr.physicalBackingId(b)) != b);
    try std.testing.expect((try mgr.physicalBackingId(c)) != try mgr.physicalBackingId(b));
    try std.testing.expectEqual(out, try mgr.physicalBackingId(out));
}

// A view (an elided reshape) reads its source's bytes until its own last use, so
// the source's slot is held that long -- and no longer: a tensor that starts after
// the view is done reuses it, while one alive during the view's reads does not.
test "workspace planner holds an aliased source's slot exactly until its last view is read" {
    const allocator = std.testing.allocator;
    var mgr = StorageManager.init(allocator);
    defer mgr.deinit();

    const input = try mgr.createTensor(.f32, &.{4}, .{});
    const src = try mgr.createTensor(.f32, &.{4}, .{});
    const view = try mgr.createTensor(.f32, &.{4}, .{});
    const during = try mgr.createTensor(.f32, &.{4}, .{});
    const w = try mgr.createTensor(.f32, &.{4}, .{});
    const z = try mgr.createTensor(.f32, &.{4}, .{});
    const after = try mgr.createTensor(.f32, &.{4}, .{});
    const out = try mgr.createTensor(.f32, &.{4}, .{});
    const owned = [_]TensorId{ src, view, during, w, z, after, out };
    for (owned) |id| try mgr.releaseTensorData(id);

    var steps = [_]PlacedStep{
        .{ .op = .{ .Unary = .{ .op = .relu, .out = src, .a = input } } }, // 0: src written
        .{ .op = .{ .Unary = .{ .op = .relu, .out = during, .a = input } } }, // 1: alive across the view's read
        .{ .op = .{ .Unary = .{ .op = .relu, .out = w, .a = view } } }, // 2: the view's last read
        .{ .op = .{ .Unary = .{ .op = .relu, .out = z, .a = during } } }, // 3
        .{ .op = .{ .Unary = .{ .op = .relu, .out = after, .a = w } } }, // 4: starts after the view is done
        .{ .op = .{ .Unary = .{ .op = .relu, .out = out, .a = after } } },
    };
    var outputs = [_]TensorId{out};
    var placements: [owned.len + 1]executable.TensorPlacement = undefined;
    placements[0] = .{ .id = input, .placement = .{} };
    for (owned, 1..) |id, i| placements[i] = .{ .id = id, .placement = .{} };
    var prog: Program = .{
        .allocator = allocator,
        .steps = &steps,
        .outputs = &outputs,
        .tensor_placements = &placements,
    };
    defer {
        for (prog.workspace_slots) |slot| allocator.free(slot.members);
        allocator.free(prog.workspace_slots);
    }

    var alias: alias_views.AliasMap = .init(allocator);
    defer alias.deinit();
    try alias.put(view, src);
    try plan(allocator, &mgr, &prog, &owned, &alias);

    const src_slot = try mgr.physicalBackingId(src);
    try std.testing.expectEqual(src_slot, try mgr.physicalBackingId(view));
    try std.testing.expect(src_slot != try mgr.physicalBackingId(during));
    try std.testing.expect(src_slot != try mgr.physicalBackingId(w));
    try std.testing.expectEqual(src_slot, try mgr.physicalBackingId(after));
}

test "workspace planner isolates loop-body reuse from the enclosing schedule" {
    const allocator = std.testing.allocator;
    var mgr = StorageManager.init(allocator);
    defer mgr.deinit();

    const input = try mgr.createTensor(.f32, &.{4}, .{});
    const outer_tmp = try mgr.createTensor(.f32, &.{4}, .{});
    const body_a = try mgr.createTensor(.f32, &.{4}, .{});
    const body_b = try mgr.createTensor(.f32, &.{100}, .{});
    const body_c = try mgr.createTensor(.f32, &.{8}, .{});
    const owned = [_]TensorId{ outer_tmp, body_a, body_b, body_c };
    for (owned) |id| try mgr.releaseTensorData(id);

    var body_steps = [_]PlacedStep{
        .{ .op = .{ .Unary = .{ .op = .relu, .out = body_a, .a = input } } },
        .{ .op = .{ .Unary = .{ .op = .relu, .out = body_b, .a = body_a } } },
        .{ .op = .{ .Unary = .{ .op = .relu, .out = body_c, .a = input } } },
    };
    var blocks = [_]executable.Block{.{ .steps = &body_steps }};
    var steps = [_]PlacedStep{
        .{ .op = .{ .Unary = .{ .op = .relu, .out = outer_tmp, .a = input } } },
        .{ .op = .{ .Loop = .{
            .trip_count = null,
            .static_max_trip_count = 2,
            .cond = null,
            .check_before = false,
            .body_block = 0,
            .carried_count = 0,
            .carried = std.mem.zeroes([executable.MAX_LOOP_CARRIED]TensorId),
            .body_carried_outputs = std.mem.zeroes([executable.MAX_LOOP_CARRIED]TensorId),
        } } },
    };
    var placements = [_]executable.TensorPlacement{
        .{ .id = input, .placement = .{} },
        .{ .id = outer_tmp, .placement = .{} },
        .{ .id = body_a, .placement = .{} },
        .{ .id = body_b, .placement = .{} },
        .{ .id = body_c, .placement = .{} },
    };
    var prog: Program = .{
        .allocator = allocator,
        .steps = &steps,
        .blocks = &blocks,
        .outputs = &[_]TensorId{},
        .tensor_placements = &placements,
    };
    defer {
        for (prog.workspace_slots) |slot| {
            allocator.free(slot.members);
        }
        allocator.free(prog.workspace_slots);
    }

    var no_alias: alias_views.AliasMap = .init(allocator);
    defer no_alias.deinit();
    try plan(allocator, &mgr, &prog, &owned, &no_alias);
    try std.testing.expectEqual(@as(usize, 3), prog.workspace_slots.len);
    try std.testing.expect((try mgr.physicalBackingId(outer_tmp)) != try mgr.physicalBackingId(body_a));
    const c_backing = try mgr.physicalBackingId(body_c);
    try std.testing.expect(c_backing == try mgr.physicalBackingId(body_a) or c_backing == try mgr.physicalBackingId(body_b));
}
