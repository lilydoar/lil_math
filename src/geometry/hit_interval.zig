/// Ordered parameters along a line or ray.
pub fn HitInterval(comptime Scalar: type) type {
    return struct {
        entry: Scalar,
        exit: Scalar,
    };
}

pub fn clipForward(comptime Scalar: type, hit: HitInterval(Scalar)) ?HitInterval(Scalar) {
    if (hit.exit < 0) return null;
    return .{ .entry = @max(0, hit.entry), .exit = hit.exit };
}
