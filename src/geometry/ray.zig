const std = @import("std");
const math = std.math;
const linalg = @import("../linalg/root.zig");

/// A ray with an origin and a direction of arbitrary length.
pub fn RayType(comptime n: comptime_int, comptime Scalar: type) type {
    const Vec = linalg.VecType(n, Scalar);

    return struct {
        const Self = @This();

        /// Starting point of the ray.
        origin: Vec,
        /// Direction vector. Its length sets the distance traveled per unit of `t`.
        dir: Vec,

        pub inline fn init(origin: Vec, dir: Vec) Self {
            return .{ .origin = origin, .dir = dir };
        }

        /// Returns `origin + t * dir`. Negative `t` evaluates behind the origin.
        /// For a unit direction, `t` is the signed distance from the origin.
        pub inline fn pointAt(self: Self, t: Scalar) Vec {
            return self.origin.add(self.dir.scale(t));
        }

        /// Returns the forward hit parameter where the ray meets `point[axis] == value`.
        pub inline fn intersectAxisPlane(self: Self, comptime axis: comptime_int, value: Scalar) ?Scalar {
            if (@typeInfo(Scalar) != .float) @compileError("intersectAxisPlane requires a float scalar");
            if (axis < 0 or axis >= n) @compileError("axis is out of range");
            const d = self.dir.v[axis];
            if (d == 0 or !math.isFinite(d)) return null;
            const t = (value - self.origin.v[axis]) / d;
            return if (math.isFinite(t) and t >= 0) t else null;
        }
    };
}

const Vec2 = linalg.Vec2;
const Vec3 = linalg.Vec3;
const Ray2 = RayType(2, f32);
const Ray3 = RayType(3, f32);
const test_eps: f32 = @sqrt(math.floatEps(f32));
fn expectApproxScalar(actual: f32, expected: f32) !void {
    if (@abs(actual - expected) > @sqrt(math.floatEps(f32))) return error.TestUnexpectedResult;
}

test "Ray: pointAt" {
    const ray = Ray3.init(
        Vec3.init(.{ 1, 2, 3 }),
        Vec3.init(.{ 0, 1, 0 }),
    );
    try std.testing.expect(ray.pointAt(0).approxEqAbs(Vec3.init(.{ 1, 2, 3 }), test_eps));
    try std.testing.expect(ray.pointAt(5).approxEqAbs(Vec3.init(.{ 1, 7, 3 }), test_eps));
    try std.testing.expect(ray.pointAt(-1).approxEqAbs(Vec3.init(.{ 1, 1, 3 }), test_eps));
}

test "Ray2: pointAt diagonal" {
    const ray = Ray2.init(
        Vec2.zero,
        Vec2.init(.{ 1, 1 }),
    );
    try std.testing.expect(ray.pointAt(3).approxEqAbs(Vec2.init(.{ 3, 3 }), test_eps));
}

test "Ray3: intersectAxisPlane hit" {
    // Ray traveling in +Y from below the Y=5 plane
    const ray = Ray3.init(
        Vec3.init(.{ 1, 0, 2 }),
        Vec3.init(.{ 0, 1, 0 }),
    );
    const t = ray.intersectAxisPlane(1, 5.0) orelse return error.TestUnexpectedResult;
    try expectApproxScalar(t, 5.0);
    const hit = ray.pointAt(t);
    try expectApproxScalar(hit.v[1], 5.0);
}

test "Ray3: intersectAxisPlane behind origin" {
    // Ray traveling in +Y but plane is at Y=-1 (behind)
    const ray = Ray3.init(
        Vec3.init(.{ 0, 0, 0 }),
        Vec3.init(.{ 0, 1, 0 }),
    );
    try std.testing.expect(ray.intersectAxisPlane(1, -1.0) == null);
}

test "Ray3: intersectAxisPlane parallel" {
    // Ray traveling in +X, parallel to Y plane
    const ray = Ray3.init(
        Vec3.init(.{ 0, 0, 0 }),
        Vec3.init(.{ 1, 0, 0 }),
    );
    try std.testing.expect(ray.intersectAxisPlane(1, 5.0) == null);
}

test "Ray3: intersectAxisPlane X axis" {
    const ray = Ray3.init(
        Vec3.init(.{ -3, 0, 0 }),
        Vec3.init(.{ 1, 0, 0 }),
    );
    const t = ray.intersectAxisPlane(0, 2.0) orelse return error.TestUnexpectedResult;
    try expectApproxScalar(t, 5.0);
}
