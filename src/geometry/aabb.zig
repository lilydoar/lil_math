const std = @import("std");
const math = std.math;
const linalg = @import("../linalg/root.zig");
const RayType = @import("ray.zig").RayType;
const hit_interval = @import("hit_interval.zig");
const HitInterval = hit_interval.HitInterval;

/// Axis-aligned bounding box in n-dimensional space.
pub fn AabbType(comptime n: comptime_int, comptime Scalar: type) type {
    const Vec = linalg.VecType(n, Scalar);
    const is_float = @typeInfo(Scalar) == .float;

    // TODO: Union style structure to allow for min,max repr and half extent repr

    return struct {
        const Self = @This();

        /// Minimum corner of the box (component-wise).
        min: Vec,
        /// Maximum corner of the box (component-wise).
        max: Vec,

        /// Asserts that each component of `min_pt` is at most the corresponding
        /// component of `max_pt`. Zero extent along an axis is valid.
        pub inline fn init(min_pt: Vec, max_pt: Vec) Self {
            std.debug.assert(@reduce(.And, min_pt.v <= max_pt.v));
            return .{ .min = min_pt, .max = max_pt };
        }

        /// Constructs an AABB from a center point and full side lengths.
        /// Requires each component of `s` to be nonnegative.
        /// Only available for float scalar types.
        pub inline fn fromCenterSize(c: Vec, s: Vec) Self {
            if (!is_float) @compileError("fromCenterSize requires a float scalar");
            const half = s.scale(0.5);
            return .{ .min = c.sub(half), .max = c.add(half) };
        }

        /// Returns the center point of the box.
        /// Only available for float scalar types.
        pub inline fn center(self: Self) Vec {
            if (!is_float) @compileError("center requires a float scalar");
            return self.min.add(self.max).scale(0.5);
        }

        /// Returns the size of the box (max - min).
        pub inline fn size(self: Self) Vec {
            return self.max.sub(self.min);
        }

        /// Returns half the size of the box.
        /// Only available for float scalar types.
        pub inline fn halfSize(self: Self) Vec {
            if (!is_float) @compileError("halfSize requires a float scalar");
            return self.max.sub(self.min).scale(0.5);
        }

        /// Returns true if point `p` is inside the box (inclusive of boundaries).
        pub inline fn contains(self: Self, p: Vec) bool {
            return @reduce(.And, p.v >= self.min.v) and @reduce(.And, p.v <= self.max.v);
        }

        /// Returns true if `other` is fully contained, including shared boundaries.
        pub inline fn containsAabb(self: Self, other: Self) bool {
            return @reduce(.And, other.min.v >= self.min.v) and @reduce(.And, other.max.v <= self.max.v);
        }

        /// Returns true if this box overlaps or touches `other`.
        pub inline fn intersects(self: Self, other: Self) bool {
            return @reduce(.And, self.max.v >= other.min.v) and @reduce(.And, self.min.v <= other.max.v);
        }

        /// Returns a new AABB that includes both this box and point `p`.
        pub inline fn expand(self: Self, p: Vec) Self {
            return .{ .min = self.min.min(p), .max = self.max.max(p) };
        }

        /// Returns a new AABB that includes both this box and `other`.
        pub inline fn merge(self: Self, other: Self) Self {
            return .{ .min = self.min.min(other.min), .max = self.max.max(other.max) };
        }

        /// Returns the closest point in the box to `p`. Returns `p` itself if
        /// it is inside or on the boundary.
        pub inline fn closestPoint(self: Self, p: Vec) Vec {
            return .{ .v = @min(@max(p.v, self.min.v), self.max.v) };
        }

        /// Returns the volume (area in 2D, volume in 3D, etc.) of the box.
        pub inline fn volume(self: Self) Scalar {
            const s = self.max.sub(self.min);
            var result: Scalar = s.v[0];
            inline for (1..n) |i| {
                result *= s.v[i];
            }
            return result;
        }

        // TODO: Move intersection queries to a collision module.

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
            if (!is_float) @compileError("intersectLine requires a float scalar");
            var entry: Scalar = -math.inf(Scalar);
            var exit: Scalar = math.inf(Scalar);

            const origins: [n]Scalar = line.origin.v;
            const directions: [n]Scalar = line.dir.v;
            const mins: [n]Scalar = self.min.v;
            const maxs: [n]Scalar = self.max.v;
            for (origins, directions, mins, maxs) |origin, dir, min, max| {
                if (!math.isFinite(dir) or !math.isFinite(origin)) return null;
                if (dir == 0) {
                    if (origin < min or origin > max) return null;
                    continue;
                }
                const lo = (min - origin) / dir;
                const hi = (max - origin) / dir;
                entry = @max(entry, @min(lo, hi));
                exit = @min(exit, @max(lo, hi));
                if (exit < entry) return null;
            }
            return if (math.isFinite(entry) and math.isFinite(exit)) .{ .entry = entry, .exit = exit } else null;
        }

        // TODO: Expanded half size
    };
}

const Vec2 = linalg.Vec2;
const Vec3 = linalg.Vec3;
const Ray3 = RayType(3, f32);
const Aabb2 = AabbType(2, f32);
const Aabb3 = AabbType(3, f32);
const test_eps: f32 = @sqrt(math.floatEps(f32));

test "Aabb: contains" {
    const box = Aabb3.init(Vec3.init(.{ -1, -1, -1 }), Vec3.init(.{ 1, 1, 1 }));
    try std.testing.expect(box.contains(Vec3.zero));
    try std.testing.expect(box.contains(Vec3.init(.{ 1, 1, 1 })));
    try std.testing.expect(!box.contains(Vec3.init(.{ 2, 0, 0 })));
}

test "Aabb: containsAabb" {
    const outer = Aabb2.init(Vec2.init(.{ 0, 0 }), Vec2.init(.{ 10, 10 }));
    const inner = Aabb2.init(Vec2.init(.{ 2, 2 }), Vec2.init(.{ 5, 5 }));
    const partial = Aabb2.init(Vec2.init(.{ 5, 5 }), Vec2.init(.{ 15, 15 }));
    try std.testing.expect(outer.containsAabb(inner));
    try std.testing.expect(!outer.containsAabb(partial));
}

test "Aabb: intersects" {
    const a = Aabb2.init(Vec2.init(.{ 0, 0 }), Vec2.init(.{ 2, 2 }));
    const b = Aabb2.init(Vec2.init(.{ 1, 1 }), Vec2.init(.{ 3, 3 }));
    const c = Aabb2.init(Vec2.init(.{ 5, 5 }), Vec2.init(.{ 6, 6 }));
    try std.testing.expect(a.intersects(b));
    try std.testing.expect(!a.intersects(c));
}

test "Aabb: center, size, halfSize, volume" {
    const box = Aabb3.init(Vec3.init(.{ -1, 0, 2 }), Vec3.init(.{ 3, 4, 8 }));
    try std.testing.expect(box.center().approxEqAbs(Vec3.init(.{ 1, 2, 5 }), test_eps));
    try std.testing.expect(box.size().approxEqAbs(Vec3.init(.{ 4, 4, 6 }), test_eps));
    try std.testing.expect(box.halfSize().approxEqAbs(Vec3.init(.{ 2, 2, 3 }), test_eps));
    try std.testing.expectEqual(@as(f32, 96), box.volume());
}

test "Aabb: fromCenterSize" {
    const box = Aabb3.fromCenterSize(Vec3.init(.{ 0, 0, 0 }), Vec3.init(.{ 4, 4, 4 }));
    try std.testing.expect(box.min.approxEqAbs(Vec3.init(.{ -2, -2, -2 }), test_eps));
    try std.testing.expect(box.max.approxEqAbs(Vec3.init(.{ 2, 2, 2 }), test_eps));
}

test "Aabb: expand and merge" {
    const box = Aabb3.init(Vec3.init(.{ 0, 0, 0 }), Vec3.init(.{ 1, 1, 1 }));
    const expanded = box.expand(Vec3.init(.{ -1, 2, 0.5 }));
    try std.testing.expect(expanded.min.approxEqAbs(Vec3.init(.{ -1, 0, 0 }), test_eps));
    try std.testing.expect(expanded.max.approxEqAbs(Vec3.init(.{ 1, 2, 1 }), test_eps));

    const other = Aabb3.init(Vec3.init(.{ -3, -3, -3 }), Vec3.init(.{ -2, -2, -2 }));
    const merged = box.merge(other);
    try std.testing.expect(merged.min.approxEqAbs(Vec3.init(.{ -3, -3, -3 }), test_eps));
    try std.testing.expect(merged.max.approxEqAbs(Vec3.init(.{ 1, 1, 1 }), test_eps));
}

test "Aabb: closestPoint" {
    const box = Aabb2.init(Vec2.init(.{ 0, 0 }), Vec2.init(.{ 4, 4 }));
    // Inside — returns the point itself
    try std.testing.expect(box.closestPoint(Vec2.init(.{ 2, 2 })).approxEqAbs(Vec2.init(.{ 2, 2 }), test_eps));
    // Outside — clamps
    try std.testing.expect(box.closestPoint(Vec2.init(.{ -1, 5 })).approxEqAbs(Vec2.init(.{ 0, 4 }), test_eps));
}

test "Aabb: intersectsRay hit" {
    const box = Aabb3.init(Vec3.init(.{ -1, -1, -1 }), Vec3.init(.{ 1, 1, 1 }));
    const ray = Ray3.init(Vec3.init(.{ -5, 0, 0 }), Vec3.init(.{ 1, 0, 0 }));
    const t = box.intersectsRay(ray) orelse return error.TestUnexpectedResult;
    // Ray hits the box at x=-1, so t=4
    try std.testing.expectEqual(@as(f32, 4), t);
}

test "Aabb: intersectsRay miss" {
    const box = Aabb3.init(Vec3.init(.{ -1, -1, -1 }), Vec3.init(.{ 1, 1, 1 }));
    const ray = Ray3.init(Vec3.init(.{ -5, 5, 0 }), Vec3.init(.{ 1, 0, 0 }));
    try std.testing.expect(box.intersectsRay(ray) == null);
}

test "Aabb: intersectsRay origin inside" {
    const box = Aabb3.init(Vec3.init(.{ -1, -1, -1 }), Vec3.init(.{ 1, 1, 1 }));
    const ray = Ray3.init(Vec3.zero, Vec3.init(.{ 1, 0, 0 }));
    const t = box.intersectsRay(ray) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(f32, 0), t);
    try std.testing.expectEqual(@as(f32, -1), box.intersectLine(ray).?.entry);
}

test "ray queries reject aabbs behind the origin and preserve signed line parameters" {
    const ray = Ray3.init(Vec3.zero, Vec3.init(.{ 2, 0, 0 }));
    const shape = Aabb3.init(Vec3.init(.{ -5, -1, -1 }), Vec3.init(.{ -3, 1, 1 }));
    try std.testing.expectEqual(null, shape.intersectRay(ray));
    try std.testing.expectEqual(null, shape.intersectRay(Ray3.init(Vec3.zero, Vec3.zero)));
    try std.testing.expectEqual(HitInterval(f32){ .entry = -2.5, .exit = -1.5 }, shape.intersectLine(ray).?);
}
