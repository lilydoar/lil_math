const std = @import("std");
const math = std.math;
const requireFloat = @import("scalar.zig").requireFloat;
const VecType = @import("vector.zig").VecType;
const MatType = @import("matrix.zig").MatType;

/// 2D rotor (geometric algebra equivalent of a complex unit phasor).
/// Represents a rotation as `cos(angle/2) + sin(angle/2) * e12`.
/// Positive angle = counter-clockwise.
pub fn Rot2Type(comptime Scalar: type) type {
    requireFloat(Scalar);
    const Vec2S = VecType(2, Scalar);
    const Mat2S = MatType(2, Scalar);
    const Mat3S = MatType(3, Scalar);

    return struct {
        const Self = @This();

        /// Scalar part (cos(angle/2))
        a: Scalar,
        /// Bivector e12 coefficient (sin(angle/2))
        b12: Scalar,

        /// The identity rotor (no rotation).
        pub const identity = Self{ .a = 1, .b12 = 0 };

        /// Create a rotor from an angle (radians). Positive = counter-clockwise.
        pub inline fn fromAngle(theta: Scalar) Self {
            const half = theta * @as(Scalar, 0.5);
            return .{ .a = @cos(half), .b12 = @sin(half) };
        }

        /// Create a rotor that rotates unit vector `from` to unit vector `to`.
        pub inline fn fromVecs(from: Vec2S, to: Vec2S) Self {
            // R = normalize(1 + from·to + from∧to)
            const d = from.dot(to);
            const w = from.v[0] * to.v[1] - from.v[1] * to.v[0]; // 2D wedge product
            const r = Self{ .a = 1 + d, .b12 = w };
            const len_sq = r.a * r.a + r.b12 * r.b12;
            if (len_sq < 1e-12) {
                // from ≈ -to: 180° rotation
                return .{ .a = 0, .b12 = 1 };
            }
            const inv_len = 1.0 / @sqrt(len_sq);
            return .{ .a = r.a * inv_len, .b12 = r.b12 * inv_len };
        }

        /// Compose two rotations. `a.mul(b)` applies `b` first, then `a`.
        pub inline fn mul(p: Self, q: Self) Self {
            return .{
                .a = p.a * q.a - p.b12 * q.b12,
                .b12 = p.a * q.b12 + p.b12 * q.a,
            };
        }

        /// Rotate a 2D vector by this rotor.
        pub inline fn rotate(self: Self, v: Vec2S) Vec2S {
            const a2 = self.a * self.a;
            const b2 = self.b12 * self.b12;
            const ab2 = 2 * self.a * self.b12;
            return .{ .v = .{
                (a2 - b2) * v.v[0] - ab2 * v.v[1],
                ab2 * v.v[0] + (a2 - b2) * v.v[1],
            } };
        }

        /// Reverse (conjugate) — the inverse rotation for a unit rotor.
        pub inline fn reverse(self: Self) Self {
            return .{ .a = self.a, .b12 = -self.b12 };
        }

        /// Compares coefficients for exact equality.
        pub inline fn eql(a: Self, b: Self) bool {
            return a.a == b.a and a.b12 == b.b12;
        }

        /// Compares coefficients using the absolute tolerance.
        pub inline fn approxEql(a: Self, b: Self, tolerance: Scalar) bool {
            return math.approxEqAbs(Scalar, a.a, b.a, tolerance) and
                math.approxEqAbs(Scalar, a.b12, b.b12, tolerance);
        }

        /// Normalize to unit length. Returns identity when the input cannot be normalized.
        pub fn normalize(self: Self) Self {
            const unit = VecType(2, Scalar).init(self.a, self.b12).normalize();
            if (unit.eql(.zero)) return .identity;
            return .{ .a = unit.v[0], .b12 = unit.v[1] };
        }

        /// Normalize without overflow, underflow, or zero-length guards.
        /// Prefer `normalize` unless the input is known to be safe.
        pub inline fn normalizeUnchecked(self: Self) Self {
            const inv_len = 1.0 / @sqrt(self.a * self.a + self.b12 * self.b12);
            return .{ .a = self.a * inv_len, .b12 = self.b12 * inv_len };
        }

        /// Convert to a 2×2 rotation matrix.
        pub inline fn toMat2(self: Self) Mat2S {
            const c = self.a * self.a - self.b12 * self.b12;
            const s = 2 * self.a * self.b12;
            return .{ .m = .{
                .{ c, s },
                .{ -s, c },
            } };
        }

        /// Convert to a 3×3 homogeneous rotation matrix.
        pub inline fn toMat3(self: Self) Mat3S {
            const c = self.a * self.a - self.b12 * self.b12;
            const s = 2 * self.a * self.b12;
            return .{ .m = .{
                .{ c, s, 0 },
                .{ -s, c, 0 },
                .{ 0, 0, 1 },
            } };
        }

        /// Extract the rotation angle in radians.
        pub inline fn angle(self: Self) Scalar {
            if (Scalar != f32 and Scalar != f64) @compileError("rotor angle requires f32 or f64");
            return 2 * math.atan2(self.b12, self.a);
        }

        /// Normalized linear interpolation.
        pub inline fn nlerp(from: Self, to: Self, t: Scalar) Self {
            // Ensure shortest path
            var to_adj = to;
            if (from.a * to.a + from.b12 * to.b12 < 0) {
                to_adj = .{ .a = -to.a, .b12 = -to.b12 };
            }
            return (Self{
                .a = from.a + (to_adj.a - from.a) * t,
                .b12 = from.b12 + (to_adj.b12 - from.b12) * t,
            }).normalize();
        }

        /// Spherical linear interpolation.
        pub inline fn slerp(from: Self, to: Self, t: Scalar) Self {
            var d = from.a * to.a + from.b12 * to.b12;
            var to_adj = to;
            if (d < 0) {
                d = -d;
                to_adj = .{ .a = -to.a, .b12 = -to.b12 };
            }
            // Fall back to nlerp when rotors are nearly parallel: acos precision degrades near d=1,
            // and nlerp error is within float epsilon below sqrt(eps) radians (~0.06° for f32).
            const nlerp_cutoff: Scalar = 1.0 - math.sqrt(math.floatEps(Scalar));
            if (d > nlerp_cutoff) {
                return nlerp(from, to_adj, t);
            }
            const theta = math.acos(d);
            const sin_theta = @sin(theta);
            const s0 = @sin((1 - t) * theta) / sin_theta;
            const s1 = @sin(t * theta) / sin_theta;
            return (Self{
                .a = from.a * s0 + to_adj.a * s1,
                .b12 = from.b12 * s0 + to_adj.b12 * s1,
            });
        }
    };
}

/// 3D rotor (geometric algebra equivalent of a unit quaternion).
/// Represents a rotation as `cos(angle/2) + sin(angle/2) * B` where B is a unit bivector.
/// Components map to quaternion as: `w=a, i=b12, j=b02, k=b01`.
pub fn Rot3Type(comptime Scalar: type) type {
    requireFloat(Scalar);
    const Vec3S = VecType(3, Scalar);
    const Mat3S = MatType(3, Scalar);
    const Mat4S = MatType(4, Scalar);

    return struct {
        const Self = @This();

        /// Scalar part (cos(angle/2))
        a: Scalar,
        /// Bivector e12 (xy-plane) coefficient
        b01: Scalar,
        /// Bivector e13 (xz-plane) coefficient
        b02: Scalar,
        /// Bivector e23 (yz-plane) coefficient
        b12: Scalar,

        /// The identity rotor (no rotation).
        pub const identity = Self{ .a = 1, .b01 = 0, .b02 = 0, .b12 = 0 };

        /// Create a rotor from an angle (radians) and a unit axis vector.
        /// The axis is the Hodge dual of the rotation plane:
        ///   x-axis → yz-plane, y-axis → xz-plane, z-axis → xy-plane.
        pub inline fn fromAxisAngle(angle: Scalar, axis: Vec3S) Self {
            const half = angle * @as(Scalar, 0.5);
            const s = @sin(half);
            return .{
                .a = @cos(half),
                .b01 = s * axis.v[2], // z → xy-plane
                .b02 = s * axis.v[1], // y → xz-plane
                .b12 = s * axis.v[0], // x → yz-plane
            };
        }

        /// Create a rotor that rotates unit vector `from` to unit vector `to`.
        pub inline fn fromVecs(from: Vec3S, to: Vec3S) Self {
            // R = normalize(1 + dot(from,to), cross(from,to) mapped to bivector)
            const d = from.dot(to);
            // cross(from, to) components → bivector via quaternion mapping
            const cx = from.v[1] * to.v[2] - from.v[2] * to.v[1];
            const cy = from.v[2] * to.v[0] - from.v[0] * to.v[2];
            const cz = from.v[0] * to.v[1] - from.v[1] * to.v[0];

            var r = Self{ .a = 1 + d, .b01 = cz, .b02 = cy, .b12 = cx };
            const len_sq = r.a * r.a + r.b01 * r.b01 + r.b02 * r.b02 + r.b12 * r.b12;

            if (len_sq < 1e-12) {
                // from ≈ -to: pick any perpendicular axis for 180° rotation
                const ax = @abs(from.v[0]);
                const ay = @abs(from.v[1]);
                const az = @abs(from.v[2]);
                const perp = if (ax < ay and ax < az)
                    Vec3S.init(1, 0, 0)
                else if (ay < az)
                    Vec3S.init(0, 1, 0)
                else
                    Vec3S.init(0, 0, 1);
                // cross(from, perp) gives a vector perpendicular to from
                const px = from.v[1] * perp.v[2] - from.v[2] * perp.v[1];
                const py = from.v[2] * perp.v[0] - from.v[0] * perp.v[2];
                const pz = from.v[0] * perp.v[1] - from.v[1] * perp.v[0];
                const plen = @sqrt(px * px + py * py + pz * pz);
                const inv = 1.0 / plen;
                // 180° rotation: a=0, bivector = unit perpendicular axis (mapped)
                return .{ .a = 0, .b01 = pz * inv, .b02 = py * inv, .b12 = px * inv };
            }

            const inv_len = 1.0 / @sqrt(len_sq);
            r.a *= inv_len;
            r.b01 *= inv_len;
            r.b02 *= inv_len;
            r.b12 *= inv_len;
            return r;
        }

        /// Create a rotor from Euler angles (radians). Convention: YXZ (yaw-pitch-roll).
        /// Applied as: roll (Z) first, then pitch (X), then yaw (Y).
        pub inline fn fromEuler(yaw: Scalar, pitch: Scalar, roll: Scalar) Self {
            // Closed form of `fromAxisAngle(yaw, Y) * fromAxisAngle(pitch, X) * fromAxisAngle(roll, Z)`.
            const half = @as(Scalar, 0.5);
            const cy = @cos(yaw * half);
            const sy = @sin(yaw * half);
            const cp = @cos(pitch * half);
            const sp = @sin(pitch * half);
            const cr = @cos(roll * half);
            const sr = @sin(roll * half);
            return .{
                .a = cy * cp * cr + sy * sp * sr,
                .b01 = cy * cp * sr - sy * sp * cr,
                .b02 = sy * cp * cr - cy * sp * sr,
                .b12 = cy * sp * cr + sy * cp * sr,
            };
        }

        /// Compose two rotations. `a.mul(b)` applies `b` first, then `a`.
        /// Equivalent to quaternion multiplication with mapping w=a, i=b12, j=b02, k=b01.
        pub inline fn mul(p: Self, q: Self) Self {
            return .{
                .a = p.a * q.a - p.b12 * q.b12 - p.b02 * q.b02 - p.b01 * q.b01,
                .b01 = p.a * q.b01 + p.b12 * q.b02 - p.b02 * q.b12 + p.b01 * q.a,
                .b02 = p.a * q.b02 - p.b12 * q.b01 + p.b02 * q.a + p.b01 * q.b12,
                .b12 = p.a * q.b12 + p.b12 * q.a + p.b02 * q.b01 - p.b01 * q.b02,
            };
        }

        /// Rotate a 3D vector by this rotor (sandwich product).
        pub inline fn rotate(self: Self, v: Vec3S) Vec3S {
            // Equivalent to: t = 2 * cross(bv, v); result = v + a*t + cross(bv, t)
            // where bv = (b12, b02, b01) is the axis-vector dual of the bivector.
            const bx = self.b12;
            const by = self.b02;
            const bz = self.b01;

            // t = 2 * cross(bv, v)
            const tx = 2 * (by * v.v[2] - bz * v.v[1]);
            const ty = 2 * (bz * v.v[0] - bx * v.v[2]);
            const tz = 2 * (bx * v.v[1] - by * v.v[0]);

            return .{ .v = .{
                v.v[0] + self.a * tx + (by * tz - bz * ty),
                v.v[1] + self.a * ty + (bz * tx - bx * tz),
                v.v[2] + self.a * tz + (bx * ty - by * tx),
            } };
        }

        /// Reverse (conjugate) — the inverse rotation for a unit rotor.
        pub inline fn reverse(self: Self) Self {
            return .{ .a = self.a, .b01 = -self.b01, .b02 = -self.b02, .b12 = -self.b12 };
        }

        /// Compares coefficients for exact equality.
        pub inline fn eql(a: Self, b: Self) bool {
            return a.a == b.a and a.b01 == b.b01 and a.b02 == b.b02 and a.b12 == b.b12;
        }

        /// Compares coefficients using the absolute tolerance.
        pub inline fn approxEql(a: Self, b: Self, tolerance: Scalar) bool {
            return math.approxEqAbs(Scalar, a.a, b.a, tolerance) and
                math.approxEqAbs(Scalar, a.b01, b.b01, tolerance) and
                math.approxEqAbs(Scalar, a.b02, b.b02, tolerance) and
                math.approxEqAbs(Scalar, a.b12, b.b12, tolerance);
        }

        /// Normalize to unit length. Returns identity when the input cannot be normalized.
        pub fn normalize(self: Self) Self {
            const unit = VecType(4, Scalar).init(self.a, self.b01, self.b02, self.b12).normalize();
            if (unit.eql(.zero)) return .identity;
            return .{ .a = unit.v[0], .b01 = unit.v[1], .b02 = unit.v[2], .b12 = unit.v[3] };
        }

        /// Normalize without overflow, underflow, or zero-length guards.
        /// Prefer `normalize` unless the input is known to be safe.
        pub inline fn normalizeUnchecked(self: Self) Self {
            const inv_len = 1.0 / @sqrt(self.a * self.a + self.b01 * self.b01 + self.b02 * self.b02 + self.b12 * self.b12);
            return .{
                .a = self.a * inv_len,
                .b01 = self.b01 * inv_len,
                .b02 = self.b02 * inv_len,
                .b12 = self.b12 * inv_len,
            };
        }

        /// Convert to a 3×3 rotation matrix.
        pub inline fn toMat3(self: Self) Mat3S {
            const w = self.a;
            const x = self.b12;
            const y = self.b02;
            const z = self.b01;

            const x2 = x + x;
            const y2 = y + y;
            const z2 = z + z;
            const xx = x * x2;
            const xy = x * y2;
            const xz = x * z2;
            const yy = y * y2;
            const yz = y * z2;
            const zz = z * z2;
            const wx = w * x2;
            const wy = w * y2;
            const wz = w * z2;

            // Column-major: m[col][row]
            return .{ .m = .{
                .{ 1 - (yy + zz), xy + wz, xz - wy },
                .{ xy - wz, 1 - (xx + zz), yz + wx },
                .{ xz + wy, yz - wx, 1 - (xx + yy) },
            } };
        }

        /// Convert to a 4×4 rotation matrix (upper-left 3×3 rotation, rest is identity).
        pub inline fn toMat4(self: Self) Mat4S {
            const w = self.a;
            const x = self.b12;
            const y = self.b02;
            const z = self.b01;

            const x2 = x + x;
            const y2 = y + y;
            const z2 = z + z;
            const xx = x * x2;
            const xy = x * y2;
            const xz = x * z2;
            const yy = y * y2;
            const yz = y * z2;
            const zz = z * z2;
            const wx = w * x2;
            const wy = w * y2;
            const wz = w * z2;

            return .{ .m = .{
                .{ 1 - (yy + zz), xy + wz, xz - wy, 0 },
                .{ xy - wz, 1 - (xx + zz), yz + wx, 0 },
                .{ xz + wy, yz - wx, 1 - (xx + yy), 0 },
                .{ 0, 0, 0, 1 },
            } };
        }

        /// Normalized linear interpolation.
        pub inline fn nlerp(from: Self, to: Self, t: Scalar) Self {
            var to_adj = to;
            if (from.a * to.a + from.b01 * to.b01 + from.b02 * to.b02 + from.b12 * to.b12 < 0) {
                to_adj = .{ .a = -to.a, .b01 = -to.b01, .b02 = -to.b02, .b12 = -to.b12 };
            }
            return (Self{
                .a = from.a + (to_adj.a - from.a) * t,
                .b01 = from.b01 + (to_adj.b01 - from.b01) * t,
                .b02 = from.b02 + (to_adj.b02 - from.b02) * t,
                .b12 = from.b12 + (to_adj.b12 - from.b12) * t,
            }).normalize();
        }

        /// Spherical linear interpolation.
        pub inline fn slerp(from: Self, to: Self, t: Scalar) Self {
            var d = from.a * to.a + from.b01 * to.b01 + from.b02 * to.b02 + from.b12 * to.b12;
            var to_adj = to;
            if (d < 0) {
                d = -d;
                to_adj = .{ .a = -to.a, .b01 = -to.b01, .b02 = -to.b02, .b12 = -to.b12 };
            }
            // Fall back to nlerp when rotors are nearly parallel: acos precision degrades near d=1.
            const nlerp_cutoff: Scalar = 1.0 - math.sqrt(math.floatEps(Scalar));
            if (d > nlerp_cutoff) {
                return nlerp(from, to_adj, t);
            }
            const theta = math.acos(d);
            const sin_theta = @sin(theta);
            const s0 = @sin((1 - t) * theta) / sin_theta;
            const s1 = @sin(t * theta) / sin_theta;
            return Self{
                .a = from.a * s0 + to_adj.a * s1,
                .b01 = from.b01 * s0 + to_adj.b01 * s1,
                .b02 = from.b02 * s0 + to_adj.b02 * s1,
                .b12 = from.b12 * s0 + to_adj.b12 * s1,
            };
        }
    };
}

const Vec2 = VecType(2, f32);
const Vec3 = VecType(3, f32);
const Vec4 = VecType(4, f32);
const Rot2 = Rot2Type(f32);
const Rot3 = Rot3Type(f32);
const eps_normal: f32 = @sqrt(math.floatEps(f32));

test "Rotor2: fromAngle + rotate" {
    const pi = math.pi;
    const e1 = Vec2.init(1, 0);
    const e2 = Vec2.init(0, 1);

    // 90° CCW: e1 → e2
    const r90 = Rot2.fromAngle(pi / 2.0);
    if (!r90.rotate(e1).approxEql(e2, eps_normal)) return error.TestUnexpectedResult;

    // 180°: e1 → -e1
    const r180 = Rot2.fromAngle(pi);
    if (!r180.rotate(e1).approxEql(Vec2.init(-1, 0), eps_normal)) return error.TestUnexpectedResult;

    // 45°
    const r45 = Rot2.fromAngle(pi / 4.0);
    const s = @sqrt(2.0) / 2.0;
    if (!r45.rotate(e1).approxEql(Vec2.init(s, s), eps_normal)) return error.TestUnexpectedResult;
}

test "Rotor2: fromVecs" {
    const e1 = Vec2.init(1, 0);
    const e2 = Vec2.init(0, 1);

    // from e1 to e2 (90° CCW)
    const r = Rot2.fromVecs(e1, e2);
    if (!r.rotate(e1).approxEql(e2, eps_normal)) return error.TestUnexpectedResult;

    // from e2 to e1 (90° CW)
    const r2 = Rot2.fromVecs(e2, e1);
    if (!r2.rotate(e2).approxEql(e1, eps_normal)) return error.TestUnexpectedResult;

    // 180° edge case
    const r180 = Rot2.fromVecs(e1, Vec2.init(-1, 0));
    if (!r180.rotate(e1).approxEql(Vec2.init(-1, 0), eps_normal)) return error.TestUnexpectedResult;
}

test "Rotor2: mul composes rotations" {
    const pi = math.pi;
    const e1 = Vec2.init(1, 0);

    // Two 45° rotations = one 90°
    const r45 = Rot2.fromAngle(pi / 4.0);
    const r90 = r45.mul(r45);
    if (!r90.rotate(e1).approxEql(Vec2.init(0, 1), eps_normal)) return error.TestUnexpectedResult;
}

test "Rotor2: reverse undoes rotation" {
    const pi = math.pi;
    const v = Vec2.init(3, 4);
    const r = Rot2.fromAngle(pi / 3.0);
    const rotated = r.rotate(v);
    const back = r.reverse().rotate(rotated);
    if (!back.approxEql(v, eps_normal)) return error.TestUnexpectedResult;
}

test "Rotor2: angle roundtrip" {
    const pi = math.pi;
    const r = Rot2.fromAngle(1.23);
    if (@abs(r.angle() - 1.23) > 1e-5) return error.TestUnexpectedResult;

    const r2 = Rot2.fromAngle(-pi / 6.0);
    if (@abs(r2.angle() - (-pi / 6.0)) > 1e-5) return error.TestUnexpectedResult;
}

test "Rotor2: toMat2 matches rotate" {
    const pi = math.pi;
    const r = Rot2.fromAngle(pi / 3.0);
    const m = r.toMat2();
    const v = Vec2.init(2, -1);
    if (!m.mulVec(v).approxEql(r.rotate(v), eps_normal)) return error.TestUnexpectedResult;
}

test "Rotor2: slerp endpoints" {
    const pi = math.pi;
    const r0 = Rot2.fromAngle(0);
    const r1 = Rot2.fromAngle(pi / 2.0);

    const s0 = Rot2.slerp(r0, r1, 0);
    if (!(@abs(s0.a - r0.a) <= eps_normal and @abs(s0.b12 - r0.b12) <= eps_normal)) return error.TestUnexpectedResult;

    const s1 = Rot2.slerp(r0, r1, 1);
    if (!(@abs(s1.a - r1.a) <= eps_normal and @abs(s1.b12 - r1.b12) <= eps_normal)) return error.TestUnexpectedResult;

    // Midpoint should be 45°
    const smid = Rot2.slerp(r0, r1, 0.5);
    if (@abs(smid.angle() - pi / 4.0) > 1e-5) return error.TestUnexpectedResult;
}

test "Rotor3: fromAxisAngle + rotate" {
    const pi = math.pi;
    const e1 = Vec3.init(1, 0, 0);
    const e2 = Vec3.init(0, 1, 0);
    const e3 = Vec3.init(0, 0, 1);

    // 90° around z: e1 → e2
    const rz = Rot3.fromAxisAngle(pi / 2.0, e3);
    if (!rz.rotate(e1).approxEql(e2, eps_normal)) return error.TestUnexpectedResult;

    // 90° around y: e1 → -e3
    const ry = Rot3.fromAxisAngle(pi / 2.0, e2);
    if (!ry.rotate(e1).approxEql(Vec3.init(0, 0, -1), eps_normal)) return error.TestUnexpectedResult;

    // 90° around x: e2 → e3
    const rx = Rot3.fromAxisAngle(pi / 2.0, e1);
    if (!rx.rotate(e2).approxEql(e3, eps_normal)) return error.TestUnexpectedResult;
}

test "Rotor3: fromVecs" {
    const e1 = Vec3.init(1, 0, 0);
    const e2 = Vec3.init(0, 1, 0);
    const e3 = Vec3.init(0, 0, 1);

    // e1 → e2
    const r = Rot3.fromVecs(e1, e2);
    if (!r.rotate(e1).approxEql(e2, eps_normal)) return error.TestUnexpectedResult;

    // e1 → e3
    const r2 = Rot3.fromVecs(e1, e3);
    if (!r2.rotate(e1).approxEql(e3, eps_normal)) return error.TestUnexpectedResult;

    // 180° edge case: e1 → -e1
    const r180 = Rot3.fromVecs(e1, Vec3.init(-1, 0, 0));
    if (!r180.rotate(e1).approxEql(Vec3.init(-1, 0, 0), eps_normal)) return error.TestUnexpectedResult;
}

test "Rotor3: mul composes rotations" {
    const pi = math.pi;
    const e1 = Vec3.init(1, 0, 0);
    const e3 = Vec3.init(0, 0, 1);

    // Two 45° around z = one 90° around z
    const r45 = Rot3.fromAxisAngle(pi / 4.0, e3);
    const r90 = r45.mul(r45);
    if (!r90.rotate(e1).approxEql(Vec3.init(0, 1, 0), eps_normal)) return error.TestUnexpectedResult;
}

test "Rotor3: reverse undoes rotation" {
    const pi = math.pi;
    const v = Vec3.init(1, 2, 3);
    const r = Rot3.fromAxisAngle(pi / 5.0, Vec3.init(1, 1, 1).normalize());
    const back = r.reverse().rotate(r.rotate(v));
    if (!back.approxEql(v, eps_normal)) return error.TestUnexpectedResult;
}

test "Rotor3: toMat3 matches rotate" {
    const pi = math.pi;
    const r = Rot3.fromAxisAngle(pi / 3.0, Vec3.init(0, 1, 1).normalize());
    const m = r.toMat3();
    const v = Vec3.init(2, -1, 3);
    if (!m.mulVec(v).approxEql(r.rotate(v), eps_normal)) return error.TestUnexpectedResult;
}

test "Rotor3: toMat4 matches rotate" {
    const pi = math.pi;
    const r = Rot3.fromAxisAngle(pi / 4.0, Vec3.init(1, 0, 0));
    const m = r.toMat4();
    const v = Vec4.init(2, -1, 3, 1);
    const rotated = r.rotate(Vec3.init(2, -1, 3));
    const mat_result = m.mulVec(v);
    if (@abs(mat_result.v[0] - rotated.v[0]) > 1e-5) return error.TestUnexpectedResult;
    if (@abs(mat_result.v[1] - rotated.v[1]) > 1e-5) return error.TestUnexpectedResult;
    if (@abs(mat_result.v[2] - rotated.v[2]) > 1e-5) return error.TestUnexpectedResult;
    if (@abs(mat_result.v[3] - 1.0) > 1e-5) return error.TestUnexpectedResult;
}

test "Rotor3: slerp endpoints and midpoint" {
    const pi = math.pi;
    const e3 = Vec3.init(0, 0, 1);
    const r0 = Rot3.identity;
    const r1 = Rot3.fromAxisAngle(pi / 2.0, e3);

    // t=0 → r0
    const s0 = Rot3.slerp(r0, r1, 0);
    if (!(@abs(s0.a - r0.a) <= eps_normal and @abs(s0.b01 - r0.b01) <= eps_normal and @abs(s0.b02 - r0.b02) <= eps_normal and @abs(s0.b12 - r0.b12) <= eps_normal)) return error.TestUnexpectedResult;

    // t=1 → r1
    const s1 = Rot3.slerp(r0, r1, 1);
    if (!(@abs(s1.a - r1.a) <= eps_normal and @abs(s1.b01 - r1.b01) <= eps_normal and @abs(s1.b02 - r1.b02) <= eps_normal and @abs(s1.b12 - r1.b12) <= eps_normal)) return error.TestUnexpectedResult;

    // t=0.5 → 45° around z
    const smid = Rot3.slerp(r0, r1, 0.5);
    const expected = Rot3.fromAxisAngle(pi / 4.0, e3);
    if (!(@abs(smid.a - expected.a) <= eps_normal and @abs(smid.b01 - expected.b01) <= eps_normal and @abs(smid.b02 - expected.b02) <= eps_normal and @abs(smid.b12 - expected.b12) <= eps_normal)) return error.TestUnexpectedResult;
}

test "Rotor3: fromEuler basic" {
    const pi = math.pi;
    const e1 = Vec3.init(1, 0, 0);
    const e2 = Vec3.init(0, 1, 0);
    const e3 = Vec3.init(0, 0, 1);

    // Pure yaw 90° around y: e1 → -e3
    const r_yaw = Rot3.fromEuler(pi / 2.0, 0, 0);
    if (!r_yaw.rotate(e1).approxEql(Vec3.init(0, 0, -1), eps_normal)) return error.TestUnexpectedResult;

    // Pure pitch 90° around x: e2 → e3
    const r_pitch = Rot3.fromEuler(0, pi / 2.0, 0);
    if (!r_pitch.rotate(e2).approxEql(e3, eps_normal)) return error.TestUnexpectedResult;

    // Pure roll 90° around z: e1 → e2
    const r_roll = Rot3.fromEuler(0, 0, pi / 2.0);
    if (!r_roll.rotate(e1).approxEql(e2, eps_normal)) return error.TestUnexpectedResult;
}

test "rotor normalize is safe by default" {
    // The unchecked path overflows to NaN at these magnitudes.
    const big2 = Rot2{ .a = 1.0e30, .b12 = 0 };
    const unit2 = big2.normalize();
    try std.testing.expectApproxEqAbs(@as(f32, 1), unit2.a, 1e-6);
    try std.testing.expectEqual(@as(f32, 0), unit2.b12);
    try std.testing.expect((Rot2{ .a = 0, .b12 = 0 }).normalize().a == 1);

    const big3 = Rot3{ .a = 1.0e30, .b01 = 0, .b02 = 0, .b12 = 0 };
    const unit3 = big3.normalize();
    try std.testing.expectApproxEqAbs(@as(f32, 1), unit3.a, 1e-6);
    try std.testing.expect((Rot3{ .a = 0, .b01 = 0, .b02 = 0, .b12 = 0 }).normalize().a == 1);
}

test "normalizeUnchecked matches normalize for well-scaled rotors" {
    const r = Rot3.fromAxisAngle(0.7, Vec3.init(1, 2, 3).normalize());
    const scaled: Rot3 = .{ .a = r.a * 3, .b01 = r.b01 * 3, .b02 = r.b02 * 3, .b12 = r.b12 * 3 };
    const safe = scaled.normalize();
    const fast = scaled.normalizeUnchecked();
    try std.testing.expectApproxEqAbs(r.a, safe.a, 1e-6);
    try std.testing.expectApproxEqAbs(r.b12, safe.b12, 1e-6);
    try std.testing.expectApproxEqAbs(r.a, fast.a, 1e-6);
    try std.testing.expectApproxEqAbs(r.b12, fast.b12, 1e-6);
}

test "Rot3d slerp does not fall back to nlerp for small angles" {
    const Rot3d = Rot3Type(f64);
    const Vec3d = VecType(3, f64);
    const a = Rot3d.fromAxisAngle(0.0, Vec3d.unit(2));
    const b = Rot3d.fromAxisAngle(0.05, Vec3d.unit(2));
    const mid = Rot3d.slerp(a, b, 0.25);
    const expected = Rot3d.fromAxisAngle(0.0125, Vec3d.unit(2));
    try std.testing.expect(@abs(mid.a - expected.a) < 1e-12);
    try std.testing.expect(@abs(mid.b12 - expected.b12) < 1e-12);
}

test "rotor equality helpers" {
    const r2 = Rot2.fromAngle(0.4);
    const r2_off = Rot2{ .a = r2.a + 1e-4, .b12 = r2.b12 };
    try std.testing.expect(r2.eql(r2));
    try std.testing.expect(!r2.eql(r2_off));
    try std.testing.expect(r2.approxEql(r2_off, 1e-3));
    try std.testing.expect(!r2.approxEql(r2_off, 1e-5));

    const r3 = Rot3.fromAxisAngle(0.4, Vec3.unit(1));
    try std.testing.expect(r3.eql(r3));
    try std.testing.expect(!r3.eql(Rot3.fromAxisAngle(0.4, Vec3.unit(2))));
    try std.testing.expect(r3.approxEql(Rot3.fromAxisAngle(0.4 + 1e-5, Vec3.unit(1)), 1e-4));
}

test "Rotor3: fromEuler closed form matches composition" {
    const cases = [_][3]f32{
        .{ 0, 0, 0 },
        .{ 0.7, 0, 0 },
        .{ 0, -0.4, 0 },
        .{ 0, 0, 1.1 },
        .{ 0.3, -0.9, 2.0 },
        .{ -1.2, 0.5, -0.25 },
        .{ math.pi, math.pi / 2.0, -math.pi },
    };
    for (cases) |ang| {
        const expected = Rot3.fromAxisAngle(ang[0], Vec3.unit(1))
            .mul(Rot3.fromAxisAngle(ang[1], Vec3.unit(0))
                .mul(Rot3.fromAxisAngle(ang[2], Vec3.unit(2))));
        const got = Rot3.fromEuler(ang[0], ang[1], ang[2]);
        try std.testing.expectApproxEqAbs(expected.a, got.a, 1e-6);
        try std.testing.expectApproxEqAbs(expected.b01, got.b01, 1e-6);
        try std.testing.expectApproxEqAbs(expected.b02, got.b02, 1e-6);
        try std.testing.expectApproxEqAbs(expected.b12, got.b12, 1e-6);
    }
}

test "rotor normalization falls back to identity for zero" {
    try std.testing.expectEqual(Rot2.identity, (Rot2{ .a = 0, .b12 = 0 }).normalize());
}
