const std = @import("std");
const math = std.math;
const requireFloat = @import("scalar.zig").requireFloat;
const VecType = @import("vec.zig").VecType;
const MatType = @import("mat.zig").MatType;
const Rotor2Type = @import("rotor.zig").Rotor2Type;
const Rotor3Type = @import("rotor.zig").Rotor3Type;

/// 2D versor (Pin(2) group element).
///
/// Represents either a rotation (even parity) or a reflection (odd parity)
/// in the Cl(2,0) Clifford algebra. A single type that unifies both proper
/// and improper isometries of the plane.
///
/// The 2 components are reinterpreted based on parity:
///   - Even: c[0] = scalar,  c[1] = e₁₂ bivector  (same layout as Rot2)
///   - Odd:  c[0] = e₁,      c[1] = e₂             (reflection normal)
///
/// Convention: the sandwich product is `α(Ṽ) · v · V` where α is the grade
/// automorphism and Ṽ is the reverse. `mul(a, b)` applies b first, then a,
/// matching `Rotor2Type.mul`. Internally this computes the Clifford product
/// with arguments swapped (`b · a`) because the vector sandwich has the
/// opposite composition order from the bivector sandwich used by Rot2.
///
/// See `docs/versor-derivation.md` for the full derivation and computational
/// verification of all formulas.
pub fn Versor2Type(comptime Scalar: type) type {
    requireFloat(Scalar);
    const Vec2S = VecType(2, Scalar);
    const Mat2S = MatType(2, Scalar);
    const Mat3S = MatType(3, Scalar);
    const Rot2S = Rotor2Type(Scalar);

    return struct {
        const Self = @This();

        /// The 2 components of the active subspace.
        /// Even: c[0] = scalar (cos θ/2), c[1] = e₁₂ (sin θ/2).
        /// Odd:  c[0] = e₁, c[1] = e₂  (unit reflection normal).
        c: [2]Scalar,
        /// Whether this versor is even (rotation) or odd (reflection).
        parity: Parity,

        pub const Parity = enum(u1) { even, odd };

        /// The identity versor (no transformation).
        pub const identity = Self{ .c = .{ 1, 0 }, .parity = .even };

        // -----------------------------------------------------------------
        // Construction
        // -----------------------------------------------------------------

        /// Create an even versor from a Rot2 rotor. No sign change needed in 2D.
        pub inline fn fromRotor(rot: Rot2S) Self {
            return .{ .c = .{ rot.a, rot.b }, .parity = .even };
        }

        /// Create an even versor from a rotation angle (radians, CCW positive).
        pub inline fn fromAngle(theta: Scalar) Self {
            return fromRotor(Rot2S.fromAngle(theta));
        }

        /// Create an odd versor (reflection) from a unit normal vector.
        /// The reflection is across the line perpendicular to `normal`.
        pub inline fn fromReflection(normal: Vec2S) Self {
            return .{ .c = .{ normal.v[0], normal.v[1] }, .parity = .odd };
        }

        // -----------------------------------------------------------------
        // Composition — mul(a, b) applies b first, then a
        // Internally computes Clifford product b · a (swapped)
        // -----------------------------------------------------------------

        /// Compose two versors. `a.mul(b)` applies `b` first, then `a`.
        pub inline fn mul(self: Self, other: Self) Self {
            // Clifford product: left = other, right = self
            return switch (self.parity) {
                .even => switch (other.parity) {
                    // Even × Even → Even (complex number multiplication)
                    .even => .{
                        .c = .{
                            other.c[0] * self.c[0] - other.c[1] * self.c[1],
                            other.c[0] * self.c[1] + other.c[1] * self.c[0],
                        },
                        .parity = .even,
                    },
                    // Odd × Even → Odd
                    .odd => .{
                        .c = .{
                            self.c[0] * other.c[0] - self.c[1] * other.c[1],
                            self.c[1] * other.c[0] + self.c[0] * other.c[1],
                        },
                        .parity = .odd,
                    },
                },
                .odd => switch (other.parity) {
                    // Even × Odd → Odd
                    .even => .{
                        .c = .{
                            other.c[0] * self.c[0] + other.c[1] * self.c[1],
                            other.c[0] * self.c[1] - other.c[1] * self.c[0],
                        },
                        .parity = .odd,
                    },
                    // Odd × Odd → Even
                    .odd => .{
                        .c = .{
                            other.c[0] * self.c[0] + other.c[1] * self.c[1],
                            other.c[0] * self.c[1] - other.c[1] * self.c[0],
                        },
                        .parity = .even,
                    },
                },
            };
        }

        // -----------------------------------------------------------------
        // Application — v → α(Ṽ) · v · V
        // -----------------------------------------------------------------

        /// Transform a 2D vector by this versor (sandwich product).
        pub inline fn apply(self: Self, v: Vec2S) Vec2S {
            return switch (self.parity) {
                .even => {
                    // α(Ṽ) = Ṽ for even. Reduces to Ṽ·v·V = standard rotor rotation.
                    const a = self.c[0];
                    const b = self.c[1];
                    const a2 = a * a;
                    const b2 = b * b;
                    const ab2: Scalar = 2 * a * b;
                    return .{ .v = .{
                        (a2 - b2) * v.v[0] - ab2 * v.v[1],
                        ab2 * v.v[0] + (a2 - b2) * v.v[1],
                    } };
                },
                .odd => {
                    // α(Ṽ) = −Ṽ for odd (grade automorphism negates vector).
                    // Reduces to reflection: v − 2(v·n)n
                    const nx = self.c[0];
                    const ny = self.c[1];
                    const d: Scalar = 2 * (v.v[0] * nx + v.v[1] * ny);
                    return .{ .v = .{
                        v.v[0] - d * nx,
                        v.v[1] - d * ny,
                    } };
                },
            };
        }

        // -----------------------------------------------------------------
        // Reverse / inverse
        // -----------------------------------------------------------------

        /// Reverse (conjugate). For unit versors, this is the inverse transformation.
        /// Even: negate e₁₂ (grade 2). Odd: no change (grade 1 is self-reverse).
        pub inline fn reverse(self: Self) Self {
            return switch (self.parity) {
                .even => .{ .c = .{ self.c[0], -self.c[1] }, .parity = .even },
                .odd => self, // grade-1 only, no grade-3 in 2D
            };
        }

        // -----------------------------------------------------------------
        // Normalization
        // -----------------------------------------------------------------

        /// Squared norm of the versor.
        pub inline fn lenSqr(self: Self) Scalar {
            return self.c[0] * self.c[0] + self.c[1] * self.c[1];
        }

        /// Returns null for zero or non-finite coefficients.
        pub fn normalizeChecked(self: Self) ?Self {
            const unit = VecType(2, Scalar).init(self.c).normalizeChecked() orelse return null;
            return .{ .c = unit.v, .parity = self.parity };
        }

        /// Normalize to unit length. Requires finite, nonzero coefficients.
        pub inline fn normalize(self: Self) Self {
            const inv_len = 1.0 / @sqrt(self.lenSqr());
            return .{ .c = .{ self.c[0] * inv_len, self.c[1] * inv_len }, .parity = self.parity };
        }

        // -----------------------------------------------------------------
        // Conversion
        // -----------------------------------------------------------------

        /// Convert to Rot2 if even. Returns null if odd (reflection).
        pub inline fn toRotor(self: Self) ?Rot2S {
            return switch (self.parity) {
                .even => .{ .a = self.c[0], .b = self.c[1] },
                .odd => null,
            };
        }

        /// Convert to a 2×2 matrix. Even → rotation matrix (det +1), odd → reflection (det −1).
        pub inline fn toMat2(self: Self) Mat2S {
            return switch (self.parity) {
                .even => {
                    const c = self.c[0] * self.c[0] - self.c[1] * self.c[1];
                    const s: Scalar = 2 * self.c[0] * self.c[1];
                    return .{ .m = .{
                        .{ c, s },
                        .{ -s, c },
                    } };
                },
                .odd => {
                    // Reflection matrix: I − 2nnᵀ
                    const nx = self.c[0];
                    const ny = self.c[1];
                    return .{ .m = .{
                        .{ 1 - 2 * nx * nx, -2 * nx * ny },
                        .{ -2 * nx * ny, 1 - 2 * ny * ny },
                    } };
                },
            };
        }

        /// Convert to a 3×3 homogeneous matrix.
        pub inline fn toMat3(self: Self) Mat3S {
            const m2 = self.toMat2();
            return .{ .m = .{
                .{ m2.m[0][0], m2.m[0][1], 0 },
                .{ m2.m[1][0], m2.m[1][1], 0 },
                .{ 0, 0, 1 },
            } };
        }

        /// Determinant of the transformation: +1 for even (rotation), −1 for odd (reflection).
        pub inline fn det(self: Self) Scalar {
            return switch (self.parity) {
                .even => 1,
                .odd => -1,
            };
        }

        // -----------------------------------------------------------------
        // Interpolation (within same parity)
        // -----------------------------------------------------------------

        /// Normalized linear interpolation. Both versors must have the same parity.
        pub inline fn nlerp(from: Self, to: Self, t: Scalar) Self {
            std.debug.assert(from.parity == to.parity);
            var to_adj = to;
            if (from.c[0] * to.c[0] + from.c[1] * to.c[1] < 0) {
                to_adj = .{ .c = .{ -to.c[0], -to.c[1] }, .parity = to.parity };
            }
            return (Self{
                .c = .{
                    from.c[0] + (to_adj.c[0] - from.c[0]) * t,
                    from.c[1] + (to_adj.c[1] - from.c[1]) * t,
                },
                .parity = from.parity,
            }).normalize();
        }

        /// Spherical linear interpolation. Both versors must have the same parity.
        pub inline fn slerp(from: Self, to: Self, t: Scalar) Self {
            std.debug.assert(from.parity == to.parity);
            var d = from.c[0] * to.c[0] + from.c[1] * to.c[1];
            var to_adj = to;
            if (d < 0) {
                d = -d;
                to_adj = .{ .c = .{ -to.c[0], -to.c[1] }, .parity = to.parity };
            }
            if (d > 0.9995) {
                return nlerp(from, to_adj, t);
            }
            const theta = math.acos(d);
            const sin_theta = @sin(theta);
            const s0 = @sin((1 - t) * theta) / sin_theta;
            const s1 = @sin(t * theta) / sin_theta;
            return Self{
                .c = .{
                    from.c[0] * s0 + to_adj.c[0] * s1,
                    from.c[1] * s0 + to_adj.c[1] * s1,
                },
                .parity = from.parity,
            };
        }
    };
}

/// 3D versor (Pin(3) group element).
///
/// Represents either a rotation (even parity) or a reflection/rotoreflection
/// (odd parity) in the Cl(3,0) Clifford algebra. Unifies all orientation-
/// preserving and orientation-reversing isometries of 3-space.
///
/// The 4 components are reinterpreted based on parity:
///   - Even: c[0] = scalar,  c[1] = e₁₂,  c[2] = e₁₃,  c[3] = e₂₃  (rotor)
///   - Odd:  c[0] = e₁,      c[1] = e₂,    c[2] = e₃,    c[3] = e₁₂₃ (reflection)
///
/// Convention: the sandwich product is `α(Ṽ) · v · V` where α is the grade
/// automorphism and Ṽ is the reverse. `mul(a, b)` applies b first, then a,
/// matching `Rotor3Type.mul`. Internally this computes the Clifford product
/// with arguments swapped (`b · a`) because the vector sandwich has the
/// opposite composition order from the bivector sandwich used by Rot3.
///
/// The e₁₃ component is NEGATED relative to the Rot3 convention due to the
/// Hodge dual: ⋆e₂ = −e₁₃. Conversions via `fromRotor`/`toRotor` handle this.
///
/// See `docs/versor-derivation.md` for the full derivation and computational
/// verification of all formulas.
pub fn Versor3Type(comptime Scalar: type) type {
    requireFloat(Scalar);
    const Vec3S = VecType(3, Scalar);
    const Mat3S = MatType(3, Scalar);
    const Mat4S = MatType(4, Scalar);
    const Rot3S = Rotor3Type(Scalar);

    return struct {
        const Self = @This();

        /// The 4 components of the active subspace.
        /// Even: (scalar, e₁₂, e₁₃, e₂₃) — rotation.
        /// Odd:  (e₁, e₂, e₃, e₁₂₃)     — reflection/rotoreflection.
        c: [4]Scalar,
        /// Whether this versor is even (rotation) or odd (reflection/rotoreflection).
        parity: Parity,

        pub const Parity = enum(u1) { even, odd };

        /// The identity versor (no transformation).
        pub const identity = Self{ .c = .{ 1, 0, 0, 0 }, .parity = .even };

        // -----------------------------------------------------------------
        // Construction
        // -----------------------------------------------------------------

        /// Create an even versor from a Rot3 rotor.
        /// Negates the e₁₃ component to convert from quaternion to GA convention.
        pub inline fn fromRotor(rot: Rot3S) Self {
            return .{ .c = .{ rot.a, rot.b01, -rot.b02, rot.b12 }, .parity = .even };
        }

        /// Create an even versor from an axis-angle rotation (GA convention).
        /// The bivector is constructed via the Hodge dual of the axis:
        /// `B = az·e₁₂ − ay·e₁₃ + ax·e₂₃`
        pub inline fn fromAxisAngle(angle: Scalar, axis: Vec3S) Self {
            return fromRotationAxisAngle(axis, angle);
        }

        pub inline fn fromRotationAxisAngle(axis: Vec3S, angle: Scalar) Self {
            const half = angle * @as(Scalar, 0.5);
            const s = @sin(half);
            return .{
                .c = .{
                    @cos(half),
                    s * axis.v[2], // e₁₂ ← az
                    -s * axis.v[1], // e₁₃ ← −ay (Hodge dual sign)
                    s * axis.v[0], // e₂₃ ← ax
                },
                .parity = .even,
            };
        }

        /// Create an even versor that rotates unit vector `from` to unit vector `to`.
        pub inline fn fromVecs(from: Vec3S, to: Vec3S) Self {
            // Delegate to Rot3 and convert.
            return fromRotor(Rot3S.fromVecs(from, to));
        }

        /// Create an odd versor (reflection) from a unit normal vector.
        /// The reflection is across the plane perpendicular to `normal`.
        pub inline fn fromReflection(normal: Vec3S) Self {
            return .{ .c = .{ normal.v[0], normal.v[1], normal.v[2], 0 }, .parity = .odd };
        }

        // -----------------------------------------------------------------
        // Composition — mul(a, b) applies b first, then a
        // Internally computes Clifford product b · a (swapped)
        //
        // The four Clifford product cases are:
        //   Left × Right → Result
        // where Left = other, Right = self (because we compute other · self).
        // -----------------------------------------------------------------

        /// Compose two versors. `a.mul(b)` applies `b` first, then `a`.
        pub inline fn mul(self: Self, other: Self) Self {
            // Clifford product: left = other, right = self
            // Dispatch on (left_parity, right_parity) = (other.parity, self.parity)
            const L = other.c;
            const R = self.c;
            return switch (other.parity) {
                .even => switch (self.parity) {
                    // Even(L) × Even(R) → Even
                    .even => .{
                        .c = .{
                            L[0] * R[0] - L[1] * R[1] - L[2] * R[2] - L[3] * R[3],
                            L[0] * R[1] + L[1] * R[0] + L[3] * R[2] - L[2] * R[3],
                            L[0] * R[2] + L[2] * R[0] - L[3] * R[1] + L[1] * R[3],
                            L[0] * R[3] + L[3] * R[0] + L[2] * R[1] - L[1] * R[2],
                        },
                        .parity = .even,
                    },
                    // Even(L) × Odd(R) → Odd
                    .odd => .{
                        .c = .{
                            L[0] * R[0] + L[1] * R[1] + L[2] * R[2] - L[3] * R[3],
                            L[0] * R[1] - L[1] * R[0] + L[2] * R[3] + L[3] * R[2],
                            L[0] * R[2] - L[1] * R[3] - L[2] * R[0] - L[3] * R[1],
                            L[0] * R[3] + L[1] * R[2] - L[2] * R[1] + L[3] * R[0],
                        },
                        .parity = .odd,
                    },
                },
                .odd => switch (self.parity) {
                    // Odd(L) × Even(R) → Odd
                    .even => .{
                        .c = .{
                            R[0] * L[0] - R[1] * L[1] - R[2] * L[2] - R[3] * L[3],
                            R[1] * L[0] + R[0] * L[1] - R[3] * L[2] + R[2] * L[3],
                            R[2] * L[0] + R[3] * L[1] + R[0] * L[2] - R[1] * L[3],
                            R[3] * L[0] - R[2] * L[1] + R[1] * L[2] + R[0] * L[3],
                        },
                        .parity = .odd,
                    },
                    // Odd(L) × Odd(R) → Even
                    .odd => .{
                        .c = .{
                            L[0] * R[0] + L[1] * R[1] + L[2] * R[2] - L[3] * R[3],
                            L[0] * R[1] - L[1] * R[0] + L[2] * R[3] + L[3] * R[2],
                            L[0] * R[2] - L[1] * R[3] - L[2] * R[0] - L[3] * R[1],
                            L[0] * R[3] + L[1] * R[2] - L[2] * R[1] + L[3] * R[0],
                        },
                        .parity = .even,
                    },
                },
            };
        }

        // -----------------------------------------------------------------
        // Application — v → α(Ṽ) · v · V
        // -----------------------------------------------------------------

        /// Transform a 3D vector by this versor (sandwich product).
        pub inline fn apply(self: Self, v: Vec3S) Vec3S {
            return switch (self.parity) {
                .even => {
                    // For even versors, α(Ṽ) = Ṽ. This is the same rotation as
                    // Rot3.rotate but via the vector sandwich with GA sign convention.
                    //
                    // The optimized formula: v + a·t + cross(bv, t)
                    // where bv is the Hodge-dual axis vector and t = 2·cross(bv, v).
                    //
                    // GA component mapping to axis vector:
                    //   e₂₃ → x, −e₁₃ → y, e₁₂ → z
                    // (the negation on e₁₃ is the Hodge dual sign)
                    const a = self.c[0];
                    const bx = self.c[3]; // e₂₃
                    const by = -self.c[2]; // −e₁₃
                    const bz = self.c[1]; // e₁₂

                    const tx: Scalar = 2 * (by * v.v[2] - bz * v.v[1]);
                    const ty: Scalar = 2 * (bz * v.v[0] - bx * v.v[2]);
                    const tz: Scalar = 2 * (bx * v.v[1] - by * v.v[0]);

                    return .{ .v = .{
                        v.v[0] + a * tx + (by * tz - bz * ty),
                        v.v[1] + a * ty + (bz * tx - bx * tz),
                        v.v[2] + a * tz + (bx * ty - by * tx),
                    } };
                },
                .odd => {
                    // For odd versors, α(Ṽ) = −Ṽ.
                    // For a pure reflection (c[3]=0): v − 2(v·n)n
                    // For a general rotoreflection, use the full formula.
                    //
                    // Compute via two Clifford products:
                    //   P = V · v  (Odd × Odd → Even)
                    //   result = −(P · Ṽ) extracted vector part
                    // where Ṽ = (c[0], c[1], c[2], −c[3]).
                    //
                    // Optimized inline expansion:
                    const x = self.c[0];
                    const y = self.c[1];
                    const z = self.c[2];
                    const w = self.c[3];
                    const vx = v.v[0];
                    const vy = v.v[1];
                    const vz = v.v[2];

                    // Step 1: P = self · v_as_odd  (Odd × Odd → Even)
                    // v_as_odd = (vx, vy, vz, 0)
                    const pa = x * vx + y * vy + z * vz; // scalar
                    const p1 = x * vy - y * vx + w * vz; // e₁₂
                    const p2 = x * vz - w * vy - z * vx; // e₁₃
                    const p3 = w * vx + y * vz - z * vy; // e₂₃

                    // Step 2: −(P · Ṽ) where Ṽ = (x, y, z, −w)
                    // P(even) × Ṽ(odd) → Odd, then negate.
                    // Using Even(pa,p1,p2,p3) × Odd(x, y, z, −w) → Odd
                    const nw = -w;
                    return .{ .v = .{
                        -(pa * x + p1 * y + p2 * z - p3 * nw),
                        -(pa * y - p1 * x + p2 * nw + p3 * z),
                        -(pa * z - p1 * nw - p2 * x - p3 * y),
                    } };
                },
            };
        }

        // -----------------------------------------------------------------
        // Reverse / inverse
        // -----------------------------------------------------------------

        /// Reverse (conjugate). For unit versors, this is the inverse transformation.
        /// Even: negate grade-2 (bivectors). Odd: negate grade-3 (trivector), keep grade-1.
        pub inline fn reverse(self: Self) Self {
            return switch (self.parity) {
                .even => .{ .c = .{ self.c[0], -self.c[1], -self.c[2], -self.c[3] }, .parity = .even },
                .odd => .{ .c = .{ self.c[0], self.c[1], self.c[2], -self.c[3] }, .parity = .odd },
            };
        }

        // -----------------------------------------------------------------
        // Normalization
        // -----------------------------------------------------------------

        /// Squared norm of the versor.
        pub inline fn lenSqr(self: Self) Scalar {
            return self.c[0] * self.c[0] + self.c[1] * self.c[1] + self.c[2] * self.c[2] + self.c[3] * self.c[3];
        }

        /// Returns null for zero or non-finite coefficients.
        pub fn normalizeChecked(self: Self) ?Self {
            const unit = VecType(4, Scalar).init(self.c).normalizeChecked() orelse return null;
            return .{ .c = unit.v, .parity = self.parity };
        }

        /// Normalize to unit length. Requires finite, nonzero coefficients.
        pub inline fn normalize(self: Self) Self {
            const inv_len = 1.0 / @sqrt(self.lenSqr());
            return .{
                .c = .{ self.c[0] * inv_len, self.c[1] * inv_len, self.c[2] * inv_len, self.c[3] * inv_len },
                .parity = self.parity,
            };
        }

        // -----------------------------------------------------------------
        // Conversion
        // -----------------------------------------------------------------

        /// Convert to Rot3 if even. Returns null if odd.
        /// Negates the e₁₃ component to convert from GA back to quaternion convention.
        pub inline fn toRotor(self: Self) ?Rot3S {
            return switch (self.parity) {
                .even => .{ .a = self.c[0], .b01 = self.c[1], .b02 = -self.c[2], .b12 = self.c[3] },
                .odd => null,
            };
        }

        /// Convert to a 3×3 matrix. Even → rotation (det +1), odd → reflection (det −1).
        pub inline fn toMat3(self: Self) Mat3S {
            return switch (self.parity) {
                .even => {
                    // Same as Rot3.toMat3 but via GA component mapping.
                    // Map GA components to quaternion: w=c[0], x=c[3](e₂₃), y=−c[2](e₁₃), z=c[1](e₁₂)
                    const w = self.c[0];
                    const ix = self.c[3];
                    const iy = -self.c[2];
                    const iz = self.c[1];

                    const x2 = ix + ix;
                    const y2 = iy + iy;
                    const z2 = iz + iz;
                    const xx = ix * x2;
                    const xy = ix * y2;
                    const xz = ix * z2;
                    const yy = iy * y2;
                    const yz = iy * z2;
                    const zz = iz * z2;
                    const wx = w * x2;
                    const wy = w * y2;
                    const wz = w * z2;

                    return .{ .m = .{
                        .{ 1 - (yy + zz), xy + wz, xz - wy },
                        .{ xy - wz, 1 - (xx + zz), yz + wx },
                        .{ xz + wy, yz - wx, 1 - (xx + yy) },
                    } };
                },
                .odd => {
                    // Build matrix by applying the versor to each basis vector.
                    const e1 = self.apply(Vec3S.init(.{ 1, 0, 0 }));
                    const e2 = self.apply(Vec3S.init(.{ 0, 1, 0 }));
                    const e3 = self.apply(Vec3S.init(.{ 0, 0, 1 }));
                    return .{ .m = .{
                        .{ e1.v[0], e1.v[1], e1.v[2] },
                        .{ e2.v[0], e2.v[1], e2.v[2] },
                        .{ e3.v[0], e3.v[1], e3.v[2] },
                    } };
                },
            };
        }

        /// Convert to a 4×4 matrix (upper-left 3×3, rest is identity).
        pub inline fn toMat4(self: Self) Mat4S {
            const m3 = self.toMat3();
            return .{ .m = .{
                .{ m3.m[0][0], m3.m[0][1], m3.m[0][2], 0 },
                .{ m3.m[1][0], m3.m[1][1], m3.m[1][2], 0 },
                .{ m3.m[2][0], m3.m[2][1], m3.m[2][2], 0 },
                .{ 0, 0, 0, 1 },
            } };
        }

        /// Determinant of the transformation: +1 for even (rotation), −1 for odd (reflection).
        pub inline fn det(self: Self) Scalar {
            return switch (self.parity) {
                .even => 1,
                .odd => -1,
            };
        }

        // -----------------------------------------------------------------
        // Interpolation (within same parity)
        // -----------------------------------------------------------------

        /// Normalized linear interpolation. Both versors must have the same parity.
        pub inline fn nlerp(from: Self, to: Self, t: Scalar) Self {
            std.debug.assert(from.parity == to.parity);
            var to_adj = to;
            const d = from.c[0] * to.c[0] + from.c[1] * to.c[1] + from.c[2] * to.c[2] + from.c[3] * to.c[3];
            if (d < 0) {
                to_adj = .{ .c = .{ -to.c[0], -to.c[1], -to.c[2], -to.c[3] }, .parity = to.parity };
            }
            return (Self{
                .c = .{
                    from.c[0] + (to_adj.c[0] - from.c[0]) * t,
                    from.c[1] + (to_adj.c[1] - from.c[1]) * t,
                    from.c[2] + (to_adj.c[2] - from.c[2]) * t,
                    from.c[3] + (to_adj.c[3] - from.c[3]) * t,
                },
                .parity = from.parity,
            }).normalize();
        }

        /// Spherical linear interpolation. Both versors must have the same parity.
        pub inline fn slerp(from: Self, to: Self, t: Scalar) Self {
            std.debug.assert(from.parity == to.parity);
            var d = from.c[0] * to.c[0] + from.c[1] * to.c[1] + from.c[2] * to.c[2] + from.c[3] * to.c[3];
            var to_adj = to;
            if (d < 0) {
                d = -d;
                to_adj = .{ .c = .{ -to.c[0], -to.c[1], -to.c[2], -to.c[3] }, .parity = to.parity };
            }
            if (d > 0.9995) {
                return nlerp(from, to_adj, t);
            }
            const theta = math.acos(d);
            const sin_theta = @sin(theta);
            const s0 = @sin((1 - t) * theta) / sin_theta;
            const s1 = @sin(t * theta) / sin_theta;
            return Self{
                .c = .{
                    from.c[0] * s0 + to_adj.c[0] * s1,
                    from.c[1] * s0 + to_adj.c[1] * s1,
                    from.c[2] * s0 + to_adj.c[2] * s1,
                    from.c[3] * s0 + to_adj.c[3] * s1,
                },
                .parity = from.parity,
            };
        }
    };
}

const Vec2 = VecType(2, f32);
const Vec3 = VecType(3, f32);
const Rot2 = Rotor2Type(f32);
const Rot3 = Rotor3Type(f32);
const Versor2 = Versor2Type(f32);
const Versor3 = Versor3Type(f32);
const eps_normal: f32 = @sqrt(math.floatEps(f32));
const eps_loose: f32 = 1e-3;

test "Versor2: identity" {
    const v = Vec2.init(.{ 3, 4 });
    const result = Versor2.identity.apply(v);
    try std.testing.expect(result.approxEqAbs(v, eps_normal));
}

test "Versor2: rotation matches Rot2" {
    const pi = math.pi;
    const angle: f32 = pi / 3.0;
    const v = Vec2.init(.{ 1, 0 });

    const rot = Rot2.fromAngle(angle);
    const versor = Versor2.fromAngle(angle);

    try std.testing.expect(rot.rotate(v).approxEqAbs(versor.apply(v), eps_normal));
}

test "Versor2: reflection across Y axis" {
    // Normal = (1, 0) → reflects X coordinate
    const refl = Versor2.fromReflection(Vec2.init(.{ 1, 0 }));
    const v = Vec2.init(.{ 3, 4 });
    const result = refl.apply(v);
    try std.testing.expect(result.approxEqAbs(Vec2.init(.{ -3, 4 }), eps_normal));
    try std.testing.expectEqual(Versor2.Parity.odd, refl.parity);
}

test "Versor2: reflection across X axis" {
    const refl = Versor2.fromReflection(Vec2.init(.{ 0, 1 }));
    const result = refl.apply(Vec2.init(.{ 3, 4 }));
    try std.testing.expect(result.approxEqAbs(Vec2.init(.{ 3, -4 }), eps_normal));
}

test "Versor2: two reflections compose to rotation" {
    // Reflecting across X then Y should give 180° rotation
    const refl_x = Versor2.fromReflection(Vec2.init(.{ 1, 0 }));
    const refl_y = Versor2.fromReflection(Vec2.init(.{ 0, 1 }));
    const composed = refl_y.mul(refl_x); // apply refl_x first
    try std.testing.expectEqual(Versor2.Parity.even, composed.parity);

    const v = Vec2.init(.{ 3, 4 });
    const result = composed.apply(v);
    try std.testing.expect(result.approxEqAbs(Vec2.init(.{ -3, -4 }), eps_normal));
}

test "Versor2: mul applies b first then a" {
    const refl = Versor2.fromReflection(Vec2.init(.{ 1, 0 }));
    const rot = Versor2.fromAngle(math.pi / 2.0);
    const composed = rot.mul(refl); // reflect first, then rotate

    const v = Vec2.init(.{ 1, 0 });
    const step1 = refl.apply(v); // (-1, 0)
    const step2 = rot.apply(step1); // (0, -1)
    const result = composed.apply(v);
    try std.testing.expect(result.approxEqAbs(step2, eps_normal));
}

test "Versor2: roundtrip toRotor/fromRotor" {
    const angle: f32 = 1.23;
    const rot = Rot2.fromAngle(angle);
    const versor = Versor2.fromRotor(rot);
    const back = versor.toRotor().?;
    try std.testing.expect(@abs(rot.a - back.a) <= eps_normal);
    try std.testing.expect(@abs(rot.b - back.b) <= eps_normal);
}

test "Versor2: toMat2 rotation" {
    const angle: f32 = math.pi / 4.0;
    const versor = Versor2.fromAngle(angle);
    const rot = Rot2.fromAngle(angle);
    try std.testing.expect(versor.toMat2().approxEqAbs(rot.toMat2(), eps_normal));
}

test "Versor2: toMat2 reflection" {
    const refl = Versor2.fromReflection(Vec2.init(.{ 1, 0 }));
    const m = refl.toMat2();
    // Should be diag(-1, 1)
    try std.testing.expect(@abs(m.m[0][0] - @as(f32, -1)) <= eps_normal);
    try std.testing.expect(@abs(m.m[1][1] - @as(f32, 1)) <= eps_normal);
}

test "Versor2: slerp endpoints" {
    const r0 = Versor2.fromAngle(0);
    const r1 = Versor2.fromAngle(math.pi / 2.0);
    const s0 = Versor2.slerp(r0, r1, 0);
    const s1 = Versor2.slerp(r0, r1, 1);
    const v = Vec2.init(.{ 1, 0 });
    try std.testing.expect(s0.apply(v).approxEqAbs(r0.apply(v), eps_normal));
    try std.testing.expect(s1.apply(v).approxEqAbs(r1.apply(v), eps_normal));
}

test "Versor2: slerp between reflections" {
    const r0 = Versor2.fromReflection(Vec2.init(.{ 1, 0 }));
    const r1 = Versor2.fromReflection(Vec2.init(.{ 0, 1 }));
    const mid = Versor2.slerp(r0, r1, 0.5);
    try std.testing.expectEqual(Versor2.Parity.odd, mid.parity);
    // Midpoint should be unit length
    try std.testing.expect(@abs(mid.lenSqr() - @as(f32, 1.0)) <= eps_normal);
}

test "Versor3: identity" {
    const v = Vec3.init(.{ 3, 4, 5 });
    const result = Versor3.identity.apply(v);
    try std.testing.expect(result.approxEqAbs(v, eps_normal));
}

test "Versor3: rotation matches Rot3" {
    const pi = math.pi;
    const axis = Vec3.init(.{ 0, 1, 0 });
    const angle: f32 = pi / 3.0;
    const v = Vec3.init(.{ 1, 0, 0 });

    const rot = Rot3.fromAxisAngle(angle, axis);
    const versor = Versor3.fromRotor(rot);

    try std.testing.expect(rot.rotate(v).approxEqAbs(versor.apply(v), eps_normal));
}

test "Versor3: fromAxisAngle matches Rot3 rotation" {
    const pi = math.pi;
    const axis = Vec3.init(.{ 0, 1, 0 });
    const v = Vec3.init(.{ 1, 0, 0 });

    // 90° around Y: (1,0,0) → (0,0,-1)
    const versor = Versor3.fromAxisAngle(pi / 2.0, axis);
    const result = versor.apply(v);
    try std.testing.expect(result.approxEqAbs(Vec3.init(.{ 0, 0, -1 }), eps_normal));

    // Also verify via Rot3
    const rot = Rot3.fromAxisAngle(pi / 2.0, axis);
    try std.testing.expect(result.approxEqAbs(rot.rotate(v), eps_normal));
}

test "Versor3: reflection across YZ plane" {
    const refl = Versor3.fromReflection(Vec3.init(.{ 1, 0, 0 }));
    const v = Vec3.init(.{ 3, 4, 5 });
    const result = refl.apply(v);
    try std.testing.expect(result.approxEqAbs(Vec3.init(.{ -3, 4, 5 }), eps_normal));
    try std.testing.expectEqual(Versor3.Parity.odd, refl.parity);
}

test "Versor3: reflection across XZ plane" {
    const refl = Versor3.fromReflection(Vec3.init(.{ 0, 1, 0 }));
    const result = refl.apply(Vec3.init(.{ 3, 4, 5 }));
    try std.testing.expect(result.approxEqAbs(Vec3.init(.{ 3, -4, 5 }), eps_normal));
}

test "Versor3: reflection across XY plane" {
    const refl = Versor3.fromReflection(Vec3.init(.{ 0, 0, 1 }));
    const result = refl.apply(Vec3.init(.{ 3, 4, 5 }));
    try std.testing.expect(result.approxEqAbs(Vec3.init(.{ 3, 4, -5 }), eps_normal));
}

test "Versor3: two reflections compose to rotation" {
    const refl_x = Versor3.fromReflection(Vec3.init(.{ 1, 0, 0 }));
    const refl_y = Versor3.fromReflection(Vec3.init(.{ 0, 1, 0 }));
    const composed = refl_y.mul(refl_x); // reflect X first, then Y
    try std.testing.expectEqual(Versor3.Parity.even, composed.parity);

    // Two perpendicular reflections = 180° rotation around Z
    const v = Vec3.init(.{ 1, 0, 0 });
    const result = composed.apply(v);
    try std.testing.expect(result.approxEqAbs(Vec3.init(.{ -1, 0, 0 }), eps_normal));
}

test "Versor3: mul applies b first then a" {
    const refl = Versor3.fromReflection(Vec3.init(.{ 1, 0, 0 }));
    const rot = Versor3.fromAxisAngle(math.pi / 2.0, Vec3.init(.{ 0, 1, 0 }));
    const composed = rot.mul(refl); // reflect first, then rotate

    const v = Vec3.init(.{ 1, 0, 0 });
    const step1 = refl.apply(v);
    const step2 = rot.apply(step1);
    const result = composed.apply(v);
    try std.testing.expect(result.approxEqAbs(step2, eps_normal));
}

test "Versor3: three-way composition" {
    const r1 = Versor3.fromReflection(Vec3.init(.{ 1, 0, 0 }));
    const r2 = Versor3.fromAxisAngle(math.pi / 4.0, Vec3.init(.{ 0, 0, 1 }));
    const r3 = Versor3.fromReflection(Vec3.init(.{ 0, 1, 0 }));

    // r3.mul(r2).mul(r1) = apply r1, then r2, then r3
    const composed = r3.mul(r2).mul(r1);

    const v = Vec3.init(.{ 1, 2, 3 });
    const step1 = r1.apply(v);
    const step2 = r2.apply(step1);
    const step3 = r3.apply(step2);
    const result = composed.apply(v);
    try std.testing.expect(result.approxEqAbs(step3, eps_loose));
}

test "Versor3: roundtrip toRotor/fromRotor" {
    const axis = Vec3.init(.{ 0.5774, 0.5774, 0.5774 });
    const angle: f32 = 1.23;
    const rot = Rot3.fromAxisAngle(angle, axis.normalize());
    const versor = Versor3.fromRotor(rot);
    const back = versor.toRotor().?;
    try std.testing.expect(@abs(rot.a - back.a) <= eps_normal);
    try std.testing.expect(@abs(rot.b01 - back.b01) <= eps_normal);
    try std.testing.expect(@abs(rot.b02 - back.b02) <= eps_normal);
    try std.testing.expect(@abs(rot.b12 - back.b12) <= eps_normal);
}

test "Versor3: toRotor returns null for odd" {
    const refl = Versor3.fromReflection(Vec3.init(.{ 1, 0, 0 }));
    try std.testing.expectEqual(@as(?Rot3, null), refl.toRotor());
}

test "Versor3: toMat3 rotation matches Rot3" {
    const axis = Vec3.init(.{ 0, 1, 0 });
    const angle: f32 = math.pi / 3.0;
    const versor = Versor3.fromAxisAngle(angle, axis);
    const rot = Rot3.fromAxisAngle(angle, axis);
    try std.testing.expect(versor.toMat3().approxEqAbs(rot.toMat3(), eps_normal));
}

test "Versor3: toMat3 reflection has det = -1" {
    const refl = Versor3.fromReflection(Vec3.init(.{ 1, 0, 0 }));
    const m = refl.toMat3();
    // det of reflection across YZ = -1
    // m should be diag(-1, 1, 1)
    try std.testing.expect(@abs(m.m[0][0] - @as(f32, -1)) <= eps_normal);
    try std.testing.expect(@abs(m.m[1][1] - @as(f32, 1)) <= eps_normal);
    try std.testing.expect(@abs(m.m[2][2] - @as(f32, 1)) <= eps_normal);
}

test "Versor3: reflection preserves length" {
    const refl = Versor3.fromReflection(Vec3.init(.{ 0.5774, 0.5774, 0.5774 }).normalize());
    const v = Vec3.init(.{ 3, 4, 5 });
    const result = refl.apply(v);
    try std.testing.expect(@abs(v.len() - result.len()) <= eps_normal);
}

test "Versor3: reverse inverts transformation" {
    const versor = Versor3.fromAxisAngle(1.23, Vec3.init(.{ 0, 1, 0 }));
    const v = Vec3.init(.{ 1, 2, 3 });
    const forward = versor.apply(v);
    const back = versor.reverse().apply(forward);
    try std.testing.expect(back.approxEqAbs(v, eps_normal));
}

test "Versor3: reverse inverts reflection" {
    const refl = Versor3.fromReflection(Vec3.init(.{ 0.5774, 0.5774, 0.5774 }).normalize());
    const v = Vec3.init(.{ 1, 2, 3 });
    const forward = refl.apply(v);
    const back = refl.reverse().apply(forward);
    try std.testing.expect(back.approxEqAbs(v, eps_normal));
}

test "Versor3: slerp endpoints" {
    const r0 = Versor3.fromAxisAngle(0, Vec3.init(.{ 0, 1, 0 }));
    const r1 = Versor3.fromAxisAngle(math.pi / 2.0, Vec3.init(.{ 0, 1, 0 }));
    const s1 = Versor3.slerp(r0, r1, 1);
    // At t=1, should match r1
    const v = Vec3.init(.{ 1, 0, 0 });
    try std.testing.expect(s1.apply(v).approxEqAbs(r1.apply(v), eps_normal));
}

test "Versor3: slerp between reflections" {
    const r0 = Versor3.fromReflection(Vec3.init(.{ 1, 0, 0 }));
    const r1 = Versor3.fromReflection(Vec3.init(.{ 0, 1, 0 }));
    const mid = Versor3.slerp(r0, r1, 0.5);
    try std.testing.expectEqual(Versor3.Parity.odd, mid.parity);
    try std.testing.expect(@abs(mid.lenSqr() - @as(f32, 1.0)) <= eps_normal);
}

test "Versor3: det" {
    const rot = Versor3.fromAxisAngle(1.0, Vec3.init(.{ 0, 1, 0 }));
    try std.testing.expectEqual(@as(f32, 1), rot.det());
    const refl = Versor3.fromReflection(Vec3.init(.{ 1, 0, 0 }));
    try std.testing.expectEqual(@as(f32, -1), refl.det());
}
