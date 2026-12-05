const std = @import("std");
const math = std.math;
const requireFloat = @import("scalar.zig").requireFloat;
const VecType = @import("vector.zig").VecType;
const MatType = @import("matrix.zig").MatType;
const Rot2Type = @import("rotor.zig").Rot2Type;
const Rot3Type = @import("rotor.zig").Rot3Type;

/// Spatial transform combining translation, rotation, and non-uniform scale.
/// Composes to a homogeneous matrix in TRS order: scale first, then rotation,
/// then translation.
///
/// `n = 2` uses `Rot2` and a 3×3 homogeneous matrix; `n = 3` uses `Rot3` and a
/// 4×4 homogeneous matrix.
pub fn TransformType(comptime n: comptime_int, comptime Scalar: type) type {
    requireFloat(Scalar);
    if (n != 2 and n != 3) @compileError("TransformType supports 2 and 3 dimensions");
    const VecN = VecType(n, Scalar);
    const RotN = if (n == 2) Rot2Type(Scalar) else Rot3Type(Scalar);
    const MatH = MatType(n + 1, Scalar);

    return struct {
        const Self = @This();

        /// Number of dimensions (2 or 3).
        pub const dim = n;
        /// Vector type this transform operates on.
        pub const Vec = VecN;
        /// Rotation type stored by this transform.
        pub const Rot = RotN;

        translation: VecN = VecN.zero,
        rotation: RotN = RotN.identity,
        scaling: VecN = VecN.splat(1),

        pub const identity: Self = .{};

        /// Homogeneous matrix: `T * R * S`.
        pub fn toMatrix(self: Self) MatH {
            const t = MatH.translation(self.translation);
            const r = if (n == 2) self.rotation.toMat3() else self.rotation.toMat4();
            const s = MatH.scaling(self.scaling);
            return t.mul(r.mul(s));
        }

        pub fn fromTranslation(v: VecN) Self {
            return .{ .translation = v };
        }

        pub fn fromRotation(r: RotN) Self {
            return .{ .rotation = r };
        }

        pub fn fromScale(v: VecN) Self {
            return .{ .scaling = v };
        }

        /// Compares translation, rotation, and scaling for exact equality.
        pub inline fn eql(a: Self, b: Self) bool {
            return a.translation.eql(b.translation) and
                a.rotation.eql(b.rotation) and
                a.scaling.eql(b.scaling);
        }

        /// Compares translation, rotation, and scaling using the absolute tolerance.
        pub inline fn approxEql(a: Self, b: Self, tolerance: Scalar) bool {
            return a.translation.approxEql(b.translation, tolerance) and
                a.rotation.approxEql(b.rotation, tolerance) and
                a.scaling.approxEql(b.scaling, tolerance);
        }

        /// Applies scale, then rotation, then translation.
        pub fn transformPoint(self: Self, point: VecN) VecN {
            return self.rotation.rotate(point.mul(self.scaling)).add(self.translation);
        }

        /// Applies scale, then rotation. Translation does not affect directions.
        pub fn transformDirection(self: Self, direction: VecN) VecN {
            return self.rotation.rotate(direction.mul(self.scaling));
        }

        /// Composition: `a.mul(b)` applies `b` first, then `a`.
        ///
        /// Exact for uniform scales; non-uniform scale combined with rotation
        /// produces shear that a TRS transform cannot represent.
        pub fn mul(a: Self, b: Self) Self {
            return .{
                .translation = a.transformPoint(b.translation),
                .rotation = a.rotation.mul(b.rotation),
                .scaling = a.scaling.mul(b.scaling),
            };
        }

        /// Returns the inverse transform, or null when a scale component is
        /// zero or non-finite.
        pub fn inverse(self: Self) ?Self {
            const scales: [n]Scalar = self.scaling.v;
            for (scales) |s| {
                if (s == 0 or !math.isFinite(s)) return null;
            }
            const inv_scaling = VecN.one.div(self.scaling);
            const inv_rotation = self.rotation.reverse();
            const inv_translation = inv_rotation.rotate(self.translation).mul(inv_scaling).neg();
            return .{
                .translation = inv_translation,
                .rotation = inv_rotation,
                .scaling = inv_scaling,
            };
        }
    };
}

const Vec2 = VecType(2, f32);
const Vec3 = VecType(3, f32);
const Mat3 = MatType(3, f32);
const Mat4 = MatType(4, f32);
const Rot2 = Rot2Type(f32);
const Rot3 = Rot3Type(f32);
const Transform2 = TransformType(2, f32);
const Transform3 = TransformType(3, f32);
const eps_normal: f32 = @sqrt(math.floatEps(f32));

test "Transform: identity produces identity matrix" {
    inline for (.{ Transform2, Transform3 }) |T| {
        const m = T.identity.toMatrix();
        inline for (0..T.dim + 1) |col| {
            inline for (0..T.dim + 1) |row| {
                const expected: f32 = if (col == row) 1.0 else 0.0;
                try std.testing.expectApproxEqAbs(expected, m.m[col][row], 1e-6);
            }
        }
    }
}

test "Transform3: translation-only" {
    const t = Transform3.fromTranslation(Vec3.init(3, 4, 5));
    try std.testing.expect(t.toMatrix().approxEql(Mat4.translation(Vec3.init(3, 4, 5)), eps_normal));
}

test "Transform2: translation-only" {
    const t = Transform2.fromTranslation(Vec2.init(3, 4));
    try std.testing.expect(t.toMatrix().approxEql(Mat3.translation(Vec2.init(3, 4)), eps_normal));
}

test "Transform3: rotation-only" {
    const rot = Rot3.fromAxisAngle(math.pi / 4.0, Vec3.unit(1));
    try std.testing.expect(Transform3.fromRotation(rot).toMatrix().approxEql(rot.toMat4(), eps_normal));
}

test "Transform2: rotation-only" {
    const rot = Rot2.fromAngle(math.pi / 4.0);
    try std.testing.expect(Transform2.fromRotation(rot).toMatrix().approxEql(rot.toMat3(), eps_normal));
}

test "Transform: TRS applies scale then rotation then translation" {
    const t = Transform3{
        .translation = Vec3.init(10, 0, 0),
        .rotation = Rot3.identity,
        .scaling = Vec3.init(2, 2, 2),
    };
    const result = t.transformPoint(Vec3.unit(0));
    try std.testing.expectApproxEqAbs(@as(f32, 12.0), result.v[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), result.v[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), result.v[2], 1e-6);

    inline for (.{ Transform2, Transform3 }) |T| {
        const V = VecType(T.dim, f32);
        var trs = T.identity;
        trs.translation = V.splat(1.5);
        trs.scaling = V.splat(2);
        const p = V.splat(3);
        try std.testing.expect(trs.toMatrix().transformPoint(p).approxEql(trs.transformPoint(p), 1e-5));
        try std.testing.expect(trs.toMatrix().transformDirection(p).approxEql(trs.transformDirection(p), 1e-5));
    }
}

test "Transform: mul composes in parent-first order" {
    inline for (.{ Transform2, Transform3 }) |T| {
        const V = VecType(T.dim, f32);
        var a = T.identity;
        a.translation = V.splat(2);
        a.scaling = V.splat(3);
        const b = T.fromRotation(if (T.dim == 2) Rot2.fromAngle(0.3) else Rot3.fromAxisAngle(0.3, Vec3.unit(2)));

        const p = V.unit(0).add(V.splat(2));
        const composed = a.mul(b).transformPoint(p);
        const sequential = a.transformPoint(b.transformPoint(p));
        try std.testing.expect(composed.approxEql(sequential, 1e-5));

        try std.testing.expect(a.mul(b).toMatrix().approxEql(a.toMatrix().mul(b.toMatrix()), 1e-5));
        try std.testing.expect(a.mul(T.identity).toMatrix().approxEql(a.toMatrix(), 1e-5));
        try std.testing.expect(T.identity.mul(a).toMatrix().approxEql(a.toMatrix(), 1e-5));
    }
}

test "Transform: equality compares all three components" {
    var t = Transform3.identity;
    t.translation = Vec3.init(1, 2, 3);
    t.rotation = Rot3.fromAxisAngle(0.5, Vec3.unit(1));
    t.scaling = Vec3.splat(2);

    try std.testing.expect(t.eql(t));
    try std.testing.expect(!t.eql(Transform3{ .translation = t.translation, .rotation = t.rotation }));
    try std.testing.expect(t.approxEql(Transform3{
        .translation = t.translation,
        .rotation = t.rotation,
        .scaling = Vec3.splat(2 + 1e-5),
    }, 1e-4));

    const t2 = Transform2{ .translation = Vec2.init(1, 2), .scaling = Vec2.splat(0.5) };
    try std.testing.expect(t2.eql(t2));
}

test "Transform: inverse round-trips" {
    inline for (.{ Transform2, Transform3 }) |T| {
        const V = VecType(T.dim, f32);
        var t = T.identity;
        t.translation = V.splat(4);
        t.scaling = V.splat(0.5);
        t.rotation = if (T.dim == 2) Rot2.fromAngle(0.7) else Rot3.fromAxisAngle(0.7, Vec3.init(1, 2, 3).normalize());

        const inv = t.inverse() orelse return error.UnexpectedNull;
        const p = V.splat(6);
        try std.testing.expect(inv.transformPoint(t.transformPoint(p)).approxEql(p, 1e-5));
        try std.testing.expect(t.transformPoint(inv.transformPoint(p)).approxEql(p, 1e-5));
        try std.testing.expect(t.mul(inv).toMatrix().approxEql(T.identity.toMatrix(), 1e-5));
    }

    try std.testing.expectEqual(null, (Transform3{ .scaling = Vec3.init(1, 0, 1) }).inverse());
    try std.testing.expectEqual(null, (Transform3{ .scaling = Vec3.init(1, math.inf(f32), 1) }).inverse());
}
