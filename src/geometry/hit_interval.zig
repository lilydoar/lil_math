const std = @import("std");

/// Ordered parameters along a line or ray.
pub fn HitIntervalType(comptime Scalar: type) type {
    return struct {
        entry: Scalar,
        exit: Scalar,

        /// Returns the forward portion of the interval: `null` when it lies
        /// entirely behind the origin, otherwise `entry` clamped to zero.
        pub fn clipForward(self: @This()) ?@This() {
            if (self.exit < 0) return null;
            return .{ .entry = @max(0, self.entry), .exit = self.exit };
        }
    };
}

test "clipForward clips behind the origin and keeps the forward part" {
    const Hit = HitIntervalType(f32);

    try std.testing.expectEqual(null, (Hit{ .entry = -3, .exit = -1 }).clipForward());
    try std.testing.expectEqual(Hit{ .entry = 0, .exit = 2 }, (Hit{ .entry = -1, .exit = 2 }).clipForward().?);
    try std.testing.expectEqual(Hit{ .entry = 1, .exit = 2 }, (Hit{ .entry = 1, .exit = 2 }).clipForward().?);
    try std.testing.expectEqual(Hit{ .entry = 0, .exit = 0 }, (Hit{ .entry = 0, .exit = 0 }).clipForward().?);
}
