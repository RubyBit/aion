// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! Windows slows the threads of an app whose window is minimized, covered or out of
//! focus, and on battery keeps them on the efficient cores. A run is as slow as its
//! slowest thread, so a worker asks to be left out of that.
//!
//! An app that has decided for its whole process (`SetProcessInformation` with
//! `ProcessPowerThrottling`), either way, keeps its say. The thread that calls aion is
//! the app's own, and is never touched.
const std = @import("std");
const builtin = @import("builtin");
const windows = std.os.windows;

/// `THREAD_POWER_THROTTLING_STATE` and `PROCESS_POWER_THROTTLING_STATE`, which are the
/// same: `control` has the mechanisms being decided, `state` the ones to turn on.
const State = extern struct {
    version: u32 = 1,
    control: u32 = 0,
    state: u32 = 0,
};
const execution_speed: u32 = 1;

const ProcessPowerThrottling: c_int = 4;
const ThreadPowerThrottling: c_int = 3;

extern "kernel32" fn GetProcessInformation(windows.HANDLE, class: c_int, info: *State, size: u32) callconv(.winapi) windows.BOOL;
extern "kernel32" fn GetThreadInformation(windows.HANDLE, class: c_int, info: *State, size: u32) callconv(.winapi) windows.BOOL;
extern "kernel32" fn SetThreadInformation(windows.HANDLE, class: c_int, info: *const State, size: u32) callconv(.winapi) windows.BOOL;

/// Ask Windows not to slow the calling thread, unless the app has decided. If it refuses,
/// the thread is only as slow as it would have been.
pub fn optOut() void {
    var process: State = .{};
    const known = GetProcessInformation(windows.GetCurrentProcess(), ProcessPowerThrottling, &process, @sizeOf(State));
    if (known.toBool() and process.control & execution_speed != 0) return;
    _ = SetThreadInformation(windows.GetCurrentThread(), ThreadPowerThrottling, &.{ .control = execution_speed }, @sizeOf(State));
}

test "a thread opts out of power throttling" {
    if (builtin.os.tag != .windows) return error.SkipZigTest;
    const opted = struct {
        fn run(out: *State) void {
            optOut();
            _ = GetThreadInformation(windows.GetCurrentThread(), ThreadPowerThrottling, out, @sizeOf(State));
        }
    };
    var state: State = .{ .state = execution_speed };
    const thread = try std.Thread.spawn(.{}, opted.run, .{&state});
    thread.join();
    try std.testing.expectEqual(State{ .control = execution_speed }, state);
}
