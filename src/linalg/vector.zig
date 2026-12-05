const std = @import("std");
const math = std.math;
const requireNumeric = @import("scalar.zig").requireNumeric;

/// Generic N-dimensional vector backed by `@Vector(n, Scalar)`.
/// Float-only operations (normalize, lerp, etc.) are gated at comptime.
pub fn VecType(comptime n: comptime_int, comptime Scalar: type) type {
    requireNumeric(Scalar);
    if (n <= 0) @compileError("dimension must be positive");
    const is_float = @typeInfo(Scalar) == .float;

    return struct {
        const Self = @This();

        /// Number of components.
        pub const dim = n;

        /// Underlying SIMD storage.
        v: @Vector(n, Scalar),

        /// The zero vector (all components zero).
        pub const zero = Self{ .v = @splat(0) };
        /// The one vector (all components one).
        pub const one = Self{ .v = @splat(1) };

        /// Constructs a vector from its components. Dimensions above four take an array.
        pub const init = switch (n) {
            1 => init1,
            2 => init2,
            3 => init3,
            4 => init4,
            else => fromArray,
        };

        fn init1(x: Scalar) Self {
            return .{ .v = .{x} };
        }

        fn init2(x: Scalar, y: Scalar) Self {
            return .{ .v = .{ x, y } };
        }

        fn init3(x: Scalar, y: Scalar, z: Scalar) Self {
            return .{ .v = .{ x, y, z } };
        }

        fn init4(x: Scalar, y: Scalar, z: Scalar, w: Scalar) Self {
            return .{ .v = .{ x, y, z, w } };
        }

        /// Constructs a vector from an array of components.
        pub inline fn fromArray(values: [n]Scalar) Self {
            return .{ .v = values };
        }

        /// Returns the components in axis order.
        pub inline fn toArray(self: Self) [n]Scalar {
            return self.v;
        }

        /// Constructs a vector from a Zig SIMD vector.
        pub inline fn fromSimd(values: @Vector(n, Scalar)) Self {
            return .{ .v = values };
        }

        /// Returns the components as a Zig SIMD vector.
        pub inline fn toSimd(self: Self) @Vector(n, Scalar) {
            return self.v;
        }

        /// Returns the unit vector for a zero-based axis.
        /// Asserts `axis < n`; the check is compiled out in release builds,
        /// so callers must pass a constant or otherwise valid axis.
        pub inline fn unit(axis: usize) Self {
            std.debug.assert(axis < n);
            var components: [n]Scalar = @splat(0);
            components[axis] = 1;
            return fromArray(components);
        }

        /// Constructs a vector with every component set to `val`.
        pub inline fn splat(val: Scalar) Self {
            return .{ .v = @splat(val) };
        }

        /// Component-wise addition.
        pub inline fn add(a: Self, b: Self) Self {
            return .{ .v = a.v + b.v };
        }

        /// Component-wise subtraction.
        pub inline fn sub(a: Self, b: Self) Self {
            return .{ .v = a.v - b.v };
        }

        /// Component-wise multiplication (Hadamard product).
        pub inline fn mul(a: Self, b: Self) Self {
            return .{ .v = a.v * b.v };
        }

        /// Component-wise division. Integer quotients truncate toward zero.
        pub inline fn div(a: Self, b: Self) Self {
            return .{ .v = a.v / b.v };
        }

        /// Scales all components by scalar `s`.
        pub inline fn scale(a: Self, s: Scalar) Self {
            return .{ .v = a.v * @as(@Vector(n, Scalar), @splat(s)) };
        }

        /// Component-wise negation.
        pub inline fn neg(a: Self) Self {
            if (@typeInfo(Scalar) == .int and @typeInfo(Scalar).int.signedness == .unsigned)
                @compileError("neg requires a signed or float scalar");
            return .{ .v = -a.v };
        }

        /// Compares components for exact equality.
        pub inline fn eql(a: Self, b: Self) bool {
            return @reduce(.And, a.v == b.v);
        }

        /// Compares each component using the absolute tolerance.
        pub fn approxEql(a: Self, b: Self, tolerance: Scalar) bool {
            if (!is_float) @compileError("approxEql requires a float scalar");
            for (@as([n]Scalar, a.v), @as([n]Scalar, b.v)) |x, y| {
                if (!math.approxEqAbs(Scalar, x, y, tolerance)) return false;
            }
            return true;
        }

        /// Component-wise magnitude. Signed integers produce unsigned lanes
        /// so the magnitude of the minimum signed value is representable.
        pub inline fn abs(a: Self) VecType(n, @TypeOf(@abs(@as(Scalar, 0)))) {
            return .{ .v = @abs(a.v) };
        }

        /// Returns the component-wise sign: `-1`, `0`, or `1` per element.
        pub inline fn sign(a: Self) Self {
            const pos: @Vector(n, Scalar) = @splat(1);
            const zeros: @Vector(n, Scalar) = @splat(0);
            if (@typeInfo(Scalar) == .int and @typeInfo(Scalar).int.signedness == .unsigned) {
                return .{ .v = @select(Scalar, a.v > zeros, pos, zeros) };
            }
            const neg_one: @Vector(n, Scalar) = @splat(-1);
            return .{ .v = @select(Scalar, a.v > zeros, pos, @select(Scalar, a.v < zeros, neg_one, zeros)) };
        }

        /// Component-wise minimum.
        pub inline fn min(a: Self, b: Self) Self {
            return .{ .v = @min(a.v, b.v) };
        }

        /// Component-wise maximum.
        pub inline fn max(a: Self, b: Self) Self {
            return .{ .v = @max(a.v, b.v) };
        }

        /// Rounds each component toward negative infinity.
        /// Only available for float scalar types.
        pub const floor = if (is_float) struct {
            fn f(a: Self) Self {
                return .{ .v = @floor(a.v) };
            }
        }.f else @compileError("floor() requires a float scalar type");

        /// Rounds each component toward positive infinity.
        /// Only available for float scalar types.
        pub const ceil = if (is_float) struct {
            fn f(a: Self) Self {
                return .{ .v = @ceil(a.v) };
            }
        }.f else @compileError("ceil() requires a float scalar type");

        /// Rounds each component to the nearest integer (half away from zero).
        /// Only available for float scalar types.
        pub const round = if (is_float) struct {
            fn f(a: Self) Self {
                return .{ .v = @round(a.v) };
            }
        }.f else @compileError("round() requires a float scalar type");

        /// Returns the dot product (sum of component-wise products).
        pub inline fn dot(a: Self, b: Self) Scalar {
            return @reduce(.Add, a.v * b.v);
        }

        /// Returns the squared Euclidean length. Prefer over `len` when
        /// only comparing magnitudes.
        pub inline fn lenSqr(a: Self) Scalar {
            return @reduce(.Add, a.v * a.v);
        }

        /// Returns the Euclidean distance. Requires a floating-point scalar.
        pub inline fn dist(a: Self, b: Self) Scalar {
            if (!is_float) @compileError("dist requires a float scalar");
            return @sqrt(a.distSqr(b));
        }

        /// Returns the squared Euclidean distance. Integer results must fit in `Scalar`.
        pub inline fn distSqr(a: Self, b: Self) Scalar {
            if (@typeInfo(Scalar) == .int and @typeInfo(Scalar).int.signedness == .unsigned) {
                return a.max(b).sub(a.min(b)).lenSqr();
            }
            return a.sub(b).lenSqr();
        }

        /// Returns the smallest component.
        pub inline fn minElement(a: Self) Scalar {
            return @reduce(.Min, a.v);
        }

        /// Returns the largest component.
        pub inline fn maxElement(a: Self) Scalar {
            return @reduce(.Max, a.v);
        }

        /// Returns the Euclidean length.
        /// Only available for float scalar types.
        pub const len = if (is_float) struct {
            fn f(a: Self) Scalar {
                return @sqrt(@reduce(.Add, a.v * a.v));
            }
        }.f else @compileError("len() requires a float scalar type");

        /// Returns a unit vector, or zero when the input cannot be normalized.
        ///
        /// Takes the direct `1 / length` path when the squared length is
        /// finite, and otherwise rescales by the largest magnitude first.
        pub fn normalize(a: Self) Self {
            if (!is_float) @compileError("normalize requires a float scalar");
            const len_sq = @reduce(.Add, a.v * a.v);
            // A finite positive squared length always has a finite inverse
            // root, so the reciprocal needs no second check.
            if (len_sq > 0 and math.isFinite(len_sq)) {
                const inv_len = 1.0 / @sqrt(len_sq);
                return .{ .v = a.v * @as(@Vector(n, Scalar), @splat(inv_len)) };
            }
            const magnitudes = @abs(a.v);
            const largest = @reduce(.Max, magnitudes);
            if (!(largest > 0) or !math.isFinite(largest)) return .zero;
            const scaled: Self = .{ .v = a.v / @as(@Vector(n, Scalar), @splat(largest)) };
            const length = scaled.len();
            if (!math.isFinite(length)) return .zero;
            return .{ .v = scaled.v / @as(@Vector(n, Scalar), @splat(length)) };
        }

        /// Returns a unit vector without overflow, underflow, or zero-length
        /// guards. Prefer `normalize` unless the input is known to be safe.
        /// Only available for float scalar types.
        pub const normalizeUnchecked = if (is_float) struct {
            fn f(a: Self) Self {
                const inv_len = 1.0 / @sqrt(@reduce(.Add, a.v * a.v));
                return .{ .v = a.v * @as(@Vector(n, Scalar), @splat(inv_len)) };
            }
        }.f else @compileError("normalizeUnchecked() requires a float scalar type");

        /// Linearly interpolates from `a` to `b` as `t` goes from 0 to 1.
        /// Values outside `[0, 1]` extrapolate. At 0 and 1 returns the corresponding endpoint.
        /// Only available for float scalar types.
        pub const lerp = if (is_float) struct {
            fn f(a: Self, b: Self, t: Scalar) Self {
                if (t == 0) return a;
                if (t == 1) return b;
                const tv: @Vector(n, Scalar) = @splat(t);
                return .{ .v = a.v + (b.v - a.v) * tv };
            }
        }.f else @compileError("lerp() requires a float scalar type");

        /// Projects `a` onto `onto`. Returns the zero vector if `onto` is zero.
        /// Only available for float scalar types.
        pub const project = if (is_float) struct {
            fn f(a: Self, onto: Self) Self {
                const onto_len_sq = @reduce(.Add, onto.v * onto.v);
                if (onto_len_sq == 0) return .{ .v = @splat(0) };
                const s: @Vector(n, Scalar) = @splat(@reduce(.Add, a.v * onto.v) / onto_len_sq);
                return .{ .v = onto.v * s };
            }
        }.f else @compileError("project() requires a float scalar type");

        /// Returns the counter-clockwise perpendicular vector: `(-y, x)`.
        /// Only available for 2D vectors.
        pub const perp = if (n == 2) struct {
            fn f(a: Self) Self {
                if (@typeInfo(Scalar) == .int and @typeInfo(Scalar).int.signedness == .unsigned)
                    @compileError("perp requires a signed or float scalar");
                return .{ .v = .{ -a.v[1], a.v[0] } };
            }
        }.f else @compileError("perp() is only defined for 2D vectors");

        /// Returns the angle from +X in radians using `atan2(y, x)`.
        /// The range is `[-π, π]`. On the negative X axis, signed zero in `y`
        /// selects `-π` or `π`.
        /// Only available for 2D vectors with f32 or f64 scalars.
        pub const angle = if (n == 2 and (Scalar == f32 or Scalar == f64)) struct {
            fn f(a: Self) Scalar {
                return math.atan2(a.v[1], a.v[0]);
            }
        }.f else @compileError("angle() requires a 2D vector with f32 or f64 scalars");

        /// 2D: returns the scalar z-component of the 3D cross product (`a.x*b.y - a.y*b.x`).
        /// 3D: returns the cross product vector, perpendicular to both operands.
        /// Only available for 2D and 3D vectors.
        pub const cross = switch (n) {
            2 => struct {
                fn f(a: Self, b: Self) Scalar {
                    return a.v[0] * b.v[1] - a.v[1] * b.v[0];
                }
            }.f,
            3 => struct {
                fn f(a: Self, b: Self) Self {
                    return .{ .v = .{
                        a.v[1] * b.v[2] - a.v[2] * b.v[1],
                        a.v[2] * b.v[0] - a.v[0] * b.v[2],
                        a.v[0] * b.v[1] - a.v[1] * b.v[0],
                    } };
                }
            }.f,
            else => @compileError("cross() is only defined for 2D and 3D vectors"),
        };
    };
}

const Vec2 = VecType(2, f32);
const Vec3 = VecType(3, f32);
const Vec3i = VecType(3, i32);

test "Vec2: arithmetic" {
    const a = Vec2.init(1, 2);
    const b = Vec2.init(3, 4);

    try std.testing.expect(a.add(b).approxEql(Vec2.init(4, 6), 0));
    try std.testing.expect(a.sub(b).approxEql(Vec2.init(-2, -2), 0));
    try std.testing.expect(a.mul(b).approxEql(Vec2.init(3, 8), 0));
    try std.testing.expect(a.scale(2).approxEql(Vec2.init(2, 4), 0));
    try std.testing.expect(a.neg().approxEql(Vec2.init(-1, -2), 0));
}

test "Vec3: arithmetic" {
    const a = Vec3.init(1, 2, 3);
    const b = Vec3.init(4, 5, 6);

    try std.testing.expect(a.add(b).approxEql(Vec3.init(5, 7, 9), 0));
    try std.testing.expect(a.sub(b).approxEql(Vec3.init(-3, -3, -3), 0));
    try std.testing.expect(a.scale(-1).approxEql(a.neg(), 0));
}

test "Vec: dot product" {
    const a = Vec3.init(1, 2, 3);
    const b = Vec3.init(4, 5, 6);
    // 1*4 + 2*5 + 3*6 = 32
    try std.testing.expectEqual(@as(f32, 32), a.dot(b));

    // Perpendicular vectors have dot = 0
    const x = Vec2.init(1, 0);
    const y = Vec2.init(0, 1);
    try std.testing.expectEqual(@as(f32, 0), x.dot(y));
}

test "Vec: length and normalize" {
    const v = Vec3.init(3, 4, 0);
    try std.testing.expectEqual(@as(f32, 25), v.lenSqr());
    try std.testing.expectEqual(@as(f32, 5), v.len());

    const n = v.normalize();
    const eps = @sqrt(math.floatEps(f32));
    try std.testing.expect(@abs(n.len() - 1.0) < eps);
    try std.testing.expect(@abs(n.v[0] - 0.6) < eps);
    try std.testing.expect(@abs(n.v[1] - 0.8) < eps);
}

test "Vec: lerp" {
    const a = Vec3.init(0, 0, 0);
    const b = Vec3.init(10, 20, 30);

    try std.testing.expect(a.lerp(b, 0).approxEql(a, 0));
    try std.testing.expect(a.lerp(b, 1).approxEql(b, 0));
    try std.testing.expect(a.lerp(b, 0.5).approxEql(Vec3.init(5, 10, 15), 0));
}

test "Vec: project" {
    const v = Vec2.init(3, 4);
    const onto = Vec2.init(1, 0);
    const proj = v.project(onto);
    try std.testing.expect(proj.approxEql(Vec2.init(3, 0), 0));
}

test "Vec: per-component operations" {
    const v = Vec3.init(-3, 0, 5);
    try std.testing.expect(v.abs().approxEql(Vec3.init(3, 0, 5), 0));
    try std.testing.expect(v.sign().approxEql(Vec3.init(-1, 0, 1), 0));

    const a = Vec3.init(1, 5, 3);
    const b = Vec3.init(4, 2, 6);
    try std.testing.expect(a.min(b).approxEql(Vec3.init(1, 2, 3), 0));
    try std.testing.expect(a.max(b).approxEql(Vec3.init(4, 5, 6), 0));
}

test "Vec: reductions" {
    const v = Vec3.init(1, 5, 3);
    try std.testing.expectEqual(@as(f32, 1), v.minElement());
    try std.testing.expectEqual(@as(f32, 5), v.maxElement());
}

test "Vec: floor, ceil, round" {
    const v = Vec2.init(1.3, -2.7);
    try std.testing.expect(v.floor().approxEql(Vec2.init(1, -3), 0));
    try std.testing.expect(v.ceil().approxEql(Vec2.init(2, -2), 0));
    try std.testing.expect(v.round().approxEql(Vec2.init(1, -3), 0));
}

test "Vec2: perp and angle" {
    const v = Vec2.init(1, 0);
    try std.testing.expect(v.perp().approxEql(Vec2.init(0, 1), 0));
    try std.testing.expectEqual(@as(f32, 0), v.angle());

    const eps = @sqrt(math.floatEps(f32));
    const up = Vec2.init(0, 1);
    try std.testing.expect(@abs(up.angle() - math.pi / 2.0) < eps);
}

test "Vec2: 2D cross product" {
    const a = Vec2.init(1, 0);
    const b = Vec2.init(0, 1);
    try std.testing.expectEqual(@as(f32, 1), a.cross(b));
    try std.testing.expectEqual(@as(f32, -1), b.cross(a));
}

test "Vec3: 3D cross product" {
    const x = Vec3.init(1, 0, 0);
    const y = Vec3.init(0, 1, 0);
    const z = Vec3.init(0, 0, 1);

    try std.testing.expect(x.cross(y).approxEql(z, 0));
    try std.testing.expect(y.cross(z).approxEql(x, 0));
    try std.testing.expect(z.cross(x).approxEql(y, 0));

    // Anti-commutativity
    try std.testing.expect(y.cross(x).approxEql(z.neg(), 0));
}

test "Vec: integer operations" {
    const a = Vec3i.init(1, 2, 3);
    const b = Vec3i.init(4, 5, 6);

    try std.testing.expect(a.add(b).eql(Vec3i.init(5, 7, 9)));
    try std.testing.expect(a.mul(b).eql(Vec3i.init(4, 10, 18)));
    try std.testing.expectEqual(@as(i32, 32), a.dot(b));
}

test "Vec: constants" {
    try std.testing.expect(Vec3.zero.approxEql(Vec3.init(0, 0, 0), 0));
    try std.testing.expect(Vec3.one.approxEql(Vec3.init(1, 1, 1), 0));
    try std.testing.expect(Vec3.splat(7).approxEql(Vec3.init(7, 7, 7), 0));
}

test "normalization handles large input and falls back for zero" {
    const large = Vec3.splat(1.0e30);
    try std.testing.expectApproxEqAbs(@as(f32, 1), large.normalize().len(), 1e-6);
    try std.testing.expect(Vec3.zero.normalize().eql(Vec3.zero));
    try std.testing.expect(Vec3.splat(math.nan(f32)).normalize().eql(Vec3.zero));
}

test "normalize is safe by default and normalizeUnchecked skips the guard" {
    const large = Vec3.splat(1.0e30);
    try std.testing.expectApproxEqAbs(@as(f32, 1), large.normalize().len(), 1e-6);
    try std.testing.expect(Vec3.zero.normalize().eql(Vec3.zero));
    try std.testing.expect(Vec3.init(3, 4, 0).normalize().approxEql(Vec3.init(0.6, 0.8, 0), 1e-6));
    try std.testing.expect(Vec3.init(3, 4, 0).normalizeUnchecked().approxEql(Vec3.init(0.6, 0.8, 0), 1e-6));
}

test "numeric equality uses a separate tolerance" {
    const a = Vec2.init(1, 2);
    const b = Vec2.init(1.01, 2);
    try std.testing.expect(!a.eql(b));
    try std.testing.expect(a.approxEql(b, 0.02));
}

test "unsigned vector sign has zero and positive lanes" {
    const U = VecType(2, u32);
    try std.testing.expect(U.init(0, 7).sign().eql(U.init(0, 1)));
}

test "signed vector magnitudes fit unsigned lanes at minimum signed value" {
    const signed = VecType(2, i32).init(math.minInt(i32), -3);
    const expected = VecType(2, u32).init(1 << 31, 3);
    try std.testing.expect(signed.abs().eql(expected));
}

test "component and array constructors agree across dimensions" {
    const V1 = VecType(1, i32);
    const V4 = VecType(4, u32);
    const V5 = VecType(5, f64);
    try std.testing.expectEqual([1]i32{7}, V1.init(7).toArray());
    try std.testing.expectEqual([2]f32{ 2, 3 }, Vec2.init(2, 3).toArray());
    try std.testing.expectEqual([3]f32{ 2, 3, 5 }, Vec3.init(2, 3, 5).toArray());
    try std.testing.expectEqual([4]u32{ 2, 3, 5, 7 }, V4.init(2, 3, 5, 7).toArray());
    const values: [5]f64 = .{ 2, 3, 5, 7, 11 };
    try std.testing.expect(V5.init(values).eql(V5.fromArray(values)));
    try std.testing.expect(V5.fromSimd(V5.fromArray(values).toSimd()).eql(V5.fromArray(values)));
}

test "unit axes and Euclidean distance" {
    try std.testing.expect(Vec3.unit(0).eql(Vec3.init(1, 0, 0)));
    try std.testing.expect(Vec3.unit(1).eql(Vec3.init(0, 1, 0)));
    const V5 = VecType(5, f32);
    try std.testing.expectEqual([5]f32{ 0, 0, 0, 0, 1 }, V5.unit(4).toArray());
    const a = Vec3.init(1, 2, 3);
    const b = Vec3.init(4, -2, 3);
    try std.testing.expectEqual(25, a.distSqr(b));
    try std.testing.expectEqual(5, b.dist(a));
    try std.testing.expectEqual(0, a.dist(a));
    const U = VecType(2, u32);
    try std.testing.expectEqual(25, U.init(1, 5).distSqr(U.init(4, 1)));
}
