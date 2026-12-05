const std = @import("std");
const math = std.math;
const linalg = @import("../linalg/root.zig");
const RayType = @import("ray.zig").RayType;

/// A line segment in n-dimensional space defined by two endpoints.
pub fn SegmentType(comptime n: comptime_int, comptime Scalar: type) type {
    const Vec = linalg.VecType(n, Scalar);
    const is_float = @typeInfo(Scalar) == .float;

    return struct {
        const Self = @This();

        /// Starting endpoint of the segment.
        a: Vec,
        /// Ending endpoint of the segment.
        b: Vec,

        pub inline fn init(a: Vec, b: Vec) Self {
            return .{ .a = a, .b = b };
        }

        /// Returns the direction vector from `a` to `b`.
        pub inline fn dir(self: Self) Vec {
            return self.b.sub(self.a);
        }

        /// Returns the midpoint of the segment.
        pub inline fn midpoint(self: Self) Vec {
            const two: Vec = .{ .v = @splat(2) };
            return self.a.add(self.b).div(two);
        }

        /// Returns a ray parameterized so `t = 0` corresponds to `a` and `t = 1`
        /// corresponds to `b`.
        pub inline fn toRay(self: Self) RayType(n, Scalar) {
            return .{ .origin = self.a, .dir = self.b.sub(self.a) };
        }

        /// Returns the squared length of the segment.
        pub inline fn lenSqr(self: Self) Scalar {
            const d = self.b.sub(self.a);
            return d.dot(d);
        }

        /// Returns the length of the segment.
        /// Only available for float scalar types.
        pub const len = if (is_float) struct {
            fn f(self: Self) Scalar {
                return @sqrt(self.lenSqr());
            }
        }.f else @compileError("len() requires a float scalar type");

        /// Returns the closest point on the segment to point `p`.
        /// Clamps the projection to the segment's endpoints. If the endpoints
        /// coincide, returns that endpoint for finite inputs.
        /// Only available for float scalar types.
        pub const closestPoint = if (is_float) struct {
            fn f(self: Self, p: Vec) Vec {
                const ab = self.b.sub(self.a);
                const ap = p.sub(self.a);
                const length_squared = ab.dot(ab);
                if (length_squared == 0) return self.a;
                var t = ap.dot(ab) / length_squared;
                t = @max(0, @min(1, t));
                return self.a.add(ab.scale(t));
            }
        }.f else @compileError("closestPoint() requires a float scalar type");
    };
}

const Vec2 = linalg.Vec2;
const Vec3 = linalg.Vec3;
const Segment2 = SegmentType(2, f32);
const Segment3 = SegmentType(3, f32);
const test_eps: f32 = @sqrt(math.floatEps(f32));

test "Segment: length and midpoint" {
    const seg = Segment3.init(
        Vec3.init(.{ 0, 0, 0 }),
        Vec3.init(.{ 3, 4, 0 }),
    );
    try std.testing.expectEqual(@as(f32, 25), seg.lenSqr());
    try std.testing.expectEqual(@as(f32, 5), seg.len());
    try std.testing.expect(seg.midpoint().approxEqAbs(Vec3.init(.{ 1.5, 2, 0 }), test_eps));
}

test "Segment: dir and toRay" {
    const seg = Segment2.init(
        Vec2.init(.{ 1, 1 }),
        Vec2.init(.{ 4, 5 }),
    );
    try std.testing.expect(seg.dir().approxEqAbs(Vec2.init(.{ 3, 4 }), test_eps));

    const ray = seg.toRay();
    try std.testing.expect(ray.origin.approxEqAbs(seg.a, test_eps));
    try std.testing.expect(ray.dir.approxEqAbs(Vec2.init(.{ 3, 4 }), test_eps));
}

test "Segment: closestPoint" {
    const seg = Segment3.init(
        Vec3.init(.{ 0, 0, 0 }),
        Vec3.init(.{ 10, 0, 0 }),
    );

    // Point projects onto middle of segment
    try std.testing.expect(seg.closestPoint(Vec3.init(.{ 5, 3, 0 })).approxEqAbs(Vec3.init(.{ 5, 0, 0 }), test_eps));

    // Point before start — clamps to a
    try std.testing.expect(seg.closestPoint(Vec3.init(.{ -5, 1, 0 })).approxEqAbs(Vec3.init(.{ 0, 0, 0 }), test_eps));

    // Point past end — clamps to b
    try std.testing.expect(seg.closestPoint(Vec3.init(.{ 15, 1, 0 })).approxEqAbs(Vec3.init(.{ 10, 0, 0 }), test_eps));
}
