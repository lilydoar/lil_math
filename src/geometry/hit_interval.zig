/// Ordered parameters along a line or ray.
pub fn HitIntervalType(comptime Scalar: type) type {
    return struct {
        entry: Scalar,
        exit: Scalar,
    };
}

pub fn clipForward(comptime Scalar: type, hit: HitIntervalType(Scalar)) ?HitIntervalType(Scalar) {
    if (hit.exit < 0) return null;
    return .{ .entry = @max(0, hit.entry), .exit = hit.exit };
}
