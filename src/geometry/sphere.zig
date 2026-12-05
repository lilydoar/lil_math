const std = @import("std");
const math = std.math;
const linalg = @import("../linalg/root.zig");
const RayType = @import("ray.zig").RayType;
const hit_interval = @import("hit_interval.zig");
const HitInterval = hit_interval.HitInterval;
const AabbType = @import("aabb.zig").AabbType;

/// A sphere (or circle in 2D) defined by center point and radius.
/// Only supports float scalar types.
pub fn SphereType(comptime n: comptime_int, comptime Scalar: type) type {
    const Vec = linalg.VecType(n, Scalar);
    const is_float = @typeInfo(Scalar) == .float;
    if (!is_float) @compileError("SphereType requires a float scalar type");

    return struct {
        const Self = @This();

        /// Center point of the sphere.
        center: Vec,
        /// Radius of the sphere. Must be non-negative.
        radius: Scalar,

        /// Asserts that `r` is nonnegative.
        pub inline fn init(c: Vec, r: Scalar) Self {
            std.debug.assert(r >= 0);
            return .{ .center = c, .radius = r };
        }

        /// Returns true if point `p` is inside the sphere (inclusive of boundary).
        pub inline fn contains(self: Self, p: Vec) bool {
            return self.center.sub(p).lenSqr() <= self.radius * self.radius;
        }

        /// Returns true if this sphere overlaps or touches `other`.
        pub inline fn intersects(self: Self, other: Self) bool {
            const r = self.radius + other.radius;
            return self.center.sub(other.center).lenSqr() <= r * r;
        }

        /// Returns true if this sphere overlaps or touches `box`.
        pub inline fn intersectsAabb(self: Self, box: AabbType(n, Scalar)) bool {
            const closest = box.closestPoint(self.center);
            return self.center.sub(closest).lenSqr() <= self.radius * self.radius;
        }

        /// Returns the forward portion of the intersection, clipped to t >= 0.
        pub fn intersectRay(self: Self, ray: RayType(n, Scalar)) ?HitInterval(Scalar) {
            return hit_interval.clipForward(Scalar, self.intersectLine(ray) orelse return null);
        }

        /// Returns the first parameter of the forward intersection.
        pub fn intersectsRay(self: Self, ray: RayType(n, Scalar)) ?Scalar {
            const hit = self.intersectRay(ray) orelse return null;
            return hit.entry;
        }

        /// Returns the signed entry and exit parameters of the entire line.
        pub fn intersectLine(self: Self, line: RayType(n, Scalar)) ?HitInterval(Scalar) {
            const offset = line.origin.sub(self.center);
            const a = line.dir.dot(line.dir);
            if (a == 0 or !math.isFinite(a)) return null;
            const b = offset.dot(line.dir);
            const c = offset.dot(offset) - self.radius * self.radius;
            const discriminant = b * b - a * c;
            if (discriminant < 0 or !math.isFinite(discriminant)) return null;
            const root = @sqrt(discriminant);
            if (root == 0) {
                const t = -b / a;
                return if (math.isFinite(t)) .{ .entry = t, .exit = t } else null;
            }
            const q = -b - math.copysign(root, b);
            const t0 = q / a;
            const t1 = c / q;
            if (!math.isFinite(t0) or !math.isFinite(t1)) return null;
            return .{ .entry = @min(t0, t1), .exit = @max(t0, t1) };
        }

        /// Returns the smallest sphere that contains both this sphere and `other`.
        /// If one sphere contains the other, returns the larger sphere.
        pub inline fn merge(self: Self, other: Self) Self {
            const d_vec = other.center.sub(self.center);
            const dist = d_vec.len();
            if (dist + other.radius <= self.radius) return self;
            if (dist + self.radius <= other.radius) return other;
            const new_radius = (dist + self.radius + other.radius) * 0.5;
            const t = (new_radius - self.radius) / dist;
            return .{
                .center = self.center.add(d_vec.scale(t)),
                .radius = new_radius,
            };
        }
    };
}

const Vec2 = linalg.Vec2;
const Vec3 = linalg.Vec3;
const Ray2 = RayType(2, f32);
const Ray3 = RayType(3, f32);
const Aabb3 = AabbType(3, f32);
const Circle = SphereType(2, f32);
const Sphere = SphereType(3, f32);
const test_eps: f32 = @sqrt(math.floatEps(f32));
fn expectApproxScalar(actual: f32, expected: f32) !void {
    if (@abs(actual - expected) > @sqrt(math.floatEps(f32))) return error.TestUnexpectedResult;
}

test "Sphere: contains" {
    const s = Sphere.init(Vec3.zero, 2);
    try std.testing.expect(s.contains(Vec3.zero));
    try std.testing.expect(s.contains(Vec3.init(.{ 1, 1, 0 })));
    try std.testing.expect(!s.contains(Vec3.init(.{ 2, 2, 0 })));
}

test "Sphere: intersects (sphere-sphere)" {
    const a = Sphere.init(Vec3.zero, 1);
    const b = Sphere.init(Vec3.init(.{ 1.5, 0, 0 }), 1);
    const c = Sphere.init(Vec3.init(.{ 5, 0, 0 }), 1);
    try std.testing.expect(a.intersects(b));
    try std.testing.expect(!a.intersects(c));
}

test "Sphere: intersectsAabb" {
    const s = Sphere.init(Vec3.init(.{ 3, 0, 0 }), 2);
    const hit = Aabb3.init(Vec3.init(.{ 0, 0, 0 }), Vec3.init(.{ 2, 2, 2 }));
    const miss = Aabb3.init(Vec3.init(.{ -5, -5, -5 }), Vec3.init(.{ -3, -3, -3 }));
    try std.testing.expect(s.intersectsAabb(hit));
    try std.testing.expect(!s.intersectsAabb(miss));
}

test "Sphere: intersectsRay hit" {
    const s = Sphere.init(Vec3.zero, 1);
    const ray = Ray3.init(Vec3.init(.{ -5, 0, 0 }), Vec3.init(.{ 1, 0, 0 }));
    const t = s.intersectsRay(ray) orelse return error.TestUnexpectedResult;
    try expectApproxScalar(t, 4);
}

test "Sphere: intersectsRay miss" {
    const s = Sphere.init(Vec3.zero, 1);
    const ray = Ray3.init(Vec3.init(.{ -5, 5, 0 }), Vec3.init(.{ 1, 0, 0 }));
    try std.testing.expect(s.intersectsRay(ray) == null);
}

test "Sphere: merge disjoint" {
    const a = Sphere.init(Vec3.init(.{ 0, 0, 0 }), 1);
    const b = Sphere.init(Vec3.init(.{ 10, 0, 0 }), 1);
    const m = a.merge(b);
    // Merged sphere should contain both
    try std.testing.expect(m.contains(Vec3.init(.{ -1, 0, 0 })));
    try std.testing.expect(m.contains(Vec3.init(.{ 11, 0, 0 })));
    try expectApproxScalar(m.radius, 6);
    try expectApproxScalar(m.center.v[0], 5);
}

test "Sphere: merge contained" {
    const outer = Sphere.init(Vec3.zero, 10);
    const inner = Sphere.init(Vec3.init(.{ 1, 0, 0 }), 2);
    const m = outer.merge(inner);
    // Should return the outer sphere unchanged
    try std.testing.expect(m.center.approxEqAbs(outer.center, test_eps));
    try std.testing.expectEqual(m.radius, outer.radius);
}

test "Circle: intersectsRay 2D" {
    const c = Circle.init(Vec2.zero, 1);
    const ray = Ray2.init(Vec2.init(.{ -3, 0 }), Vec2.init(.{ 1, 0 }));
    const t = c.intersectsRay(ray) orelse return error.TestUnexpectedResult;
    try expectApproxScalar(t, 2);
}

test "ray queries reject spheres behind the origin and preserve signed line parameters" {
    const ray = Ray3.init(Vec3.zero, Vec3.init(.{ 2, 0, 0 }));
    const shape = Sphere.init(Vec3.init(.{ -4, 0, 0 }), 1);
    try std.testing.expectEqual(null, shape.intersectRay(ray));
    try std.testing.expectEqual(null, shape.intersectRay(Ray3.init(Vec3.zero, Vec3.zero)));
    try std.testing.expectEqual(HitInterval(f32){ .entry = -2.5, .exit = -1.5 }, shape.intersectLine(ray).?);
}
