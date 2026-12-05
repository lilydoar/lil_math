//! Animated value interpolation with pluggable easing.
//!
//! `InterpType(T, Time, blendFn, options)` transitions between values of type
//! `T` using timestamps and durations of type `Time`.
//!
//! ## Quick start
//!
//! ```zig
//! const std = @import("std");
//! const math = @import("lil_math");
//!
//! test "sample halfway through a transition" {
//!     var pos = math.interp.InterpVec3.init(0, 0, 0);
//!     try pos.setDuration(0.5);
//!     try pos.set(.{ 10, 0, 0 }, 2.0);
//!     try std.testing.expectEqual(@as(f32, 5), pos.get(2.25)[0]);
//! }
//! ```
//!
//! ## Pre-defined aliases
//!
//! | Alias | Type | Blend |
//! |---|---|---|
//! | `Interp` / `Interpd` | f32 / f64 | linear scalar |
//! | `InterpVec2..4` / `InterpVec2d..4d` | @Vector(n, f32/f64) | linear vector |
//! | `InterpRot2/3` / `InterpRot2d/3d` | Rotor | slerp |
//! | `InterpVersor2/3` / `InterpVersor2d/3d` | Versor | slerp, same parity |
//!
//! Built-in vector interpolators take components in `init` and an existing
//! SIMD vector in `fromValue`. Generic `InterpType` takes one value in `init`.
//!
//! ## Easing functions
//!
//! The curve is a type parameter, set through `InterpOptions`. The aliases use
//! `linear`, which passes progress through; `none` returns the exact target
//! from the start time.
//!
//! ```zig
//! const Eased = math.interp.InterpVecType(3, f32, .{ .easing = &math.interp.easeInQuad });
//! ```

const std = @import("std");
const math = std.math;
const linalg = @import("linalg/root.zig");
const expectApproxEqAbs = std.testing.expectApproxEqAbs;

// ---------------------------------------------------------------------------
// InterpType — unified interpolation for any type with a blend kernel
// ---------------------------------------------------------------------------

/// Optional configuration for an interpolator type.
///
/// `easing` is applied to normalized progress before blending, and must
/// satisfy `f(0) == 0` to preserve continuity when retargeting. Changing
/// curves means constructing a different interpolator type and replacing the
/// value.
pub const InterpOptions = struct {
    easing: *const fn (f32) f32 = &linear,
};

/// Interpolates values of type `T` using the floating-point time type `Time`.
/// Use the same time unit for timestamps and durations.
///
/// `blendFn` receives the start and end values and the eased progress as `f32`.
/// For continuous transitions, it should return the start value at progress 0
/// and reproduce a value when both endpoints are equal. Use `Blend` for
/// common kernels or pass a custom function such as `InterpType(T, f64, &blend, .{})`.
pub fn InterpType(
    comptime T: type,
    comptime Time: type,
    comptime blendFn: *const fn (T, T, f32) T,
    comptime options: InterpOptions,
) type {
    return Interpolator(T, Time, blendFn, options.easing, null, false);
}

fn Interpolator(
    comptime T: type,
    comptime Time: type,
    comptime blendFn: *const fn (T, T, f32) T,
    comptime easing: *const fn (f32) f32,
    comptime compatible: ?*const fn (T, T) bool,
    comptime component_init: bool,
) type {
    if (@typeInfo(Time) != .float) @compileError("interpolation requires a float time type");
    return struct {
        /// Value at the beginning of the current transition.
        /// Updated by `set` to the sampled value at the moment of retargeting,
        /// ensuring continuity across mid-flight changes.
        start: T,
        /// Target value the transition is moving toward.
        end: T,
        /// Absolute time (same unit as arguments to `get`/`set`) at which the
        /// current transition began.
        start_time: Time,
        /// Duration in the same unit as the timestamps.
        duration: Time = 1,

        const Self = @This();

        const Component = if (component_init) @typeInfo(T).vector.child else void;

        /// Initializes from components for the built-in vector types, or from one value otherwise.
        pub const init = if (component_init) switch (@typeInfo(T).vector.len) {
            2 => init2,
            3 => init3,
            4 => init4,
            else => unreachable,
        } else fromValue;

        fn init2(x: Component, y: Component) Self {
            return fromValue(.{ x, y });
        }

        fn init3(x: Component, y: Component, z: Component) Self {
            return fromValue(.{ x, y, z });
        }

        fn init4(x: Component, y: Component, z: Component, w: Component) Self {
            return fromValue(.{ x, y, z, w });
        }

        /// Initializes both endpoints to `initial_value` and sets the start time to zero.
        pub fn fromValue(initial_value: T) Self {
            return .{
                .start = initial_value,
                .end = initial_value,
                .start_time = 0.0,
            };
        }

        /// Samples the transition, returning the start before it begins and
        /// the exact end once its duration has elapsed.
        pub fn get(self: Self, current_time: Time) T {
            const elapsed = current_time - self.start_time;
            if (!(elapsed >= 0)) return self.start;
            if (elapsed >= self.duration) return self.end;
            const t: f32 = @min(@as(f32, @floatCast(elapsed / self.duration)), 0x1.fffffep-1);
            const eased = easing(t);
            if (eased == 0) return self.start;
            if (eased == 1) return self.end;
            return blendFn(self.start, self.end, eased);
        }

        /// Retargets from the current sampled value. On error, preserves the transition.
        pub fn set(self: *Self, new_value: T, current_time: Time) error{ InvalidTime, IncompatibleEndpoints }!void {
            if (!math.isFinite(current_time)) return error.InvalidTime;
            const start = self.get(current_time);
            if (compatible) |check| {
                if (!check(start, new_value)) return error.IncompatibleEndpoints;
            }
            self.start = start;
            self.end = new_value;
            self.start_time = current_time;
        }

        /// Sets a finite, positive duration for the current and subsequent transitions.
        pub fn setDuration(self: *Self, duration: Time) error{InvalidDuration}!void {
            if (!(duration > 0) or !math.isFinite(duration)) return error.InvalidDuration;
            self.duration = duration;
        }

        /// Returns true once the configured duration has elapsed.
        pub fn isDone(self: Self, current_time: Time) bool {
            return current_time - self.start_time >= self.duration;
        }

        /// Returns elapsed time divided by duration, clamped to `[0, 1]` before easing.
        pub fn progress(self: Self, current_time: Time) Time {
            return @min(1, @max(0, (current_time - self.start_time) / self.duration));
        }
    };
}

// ---------------------------------------------------------------------------
// Blend — kernel functions for common type domains
// ---------------------------------------------------------------------------

/// Blend kernel generators for use with `InterpType`.
///
/// Each function returns a comptime function pointer suitable for the
/// `blendFn` parameter of `InterpType`.
pub const Blend = struct {
    /// Linear interpolation for scalar float types (f32, f64).
    /// Kernel: `a + (b - a) * t`
    pub fn scalar(comptime T: type) *const fn (T, T, f32) T {
        return &struct {
            fn f(a: T, b: T, t: f32) T {
                const tt: T = @floatCast(t);
                return a + (b - a) * tt;
            }
        }.f;
    }

    /// Linear interpolation for `@Vector(n, S)` types.
    /// Kernel: `a + (b - a) * @splat(t)` — easing broadcast across all lanes.
    pub fn vector(comptime n: comptime_int, comptime S: type) *const fn (@Vector(n, S), @Vector(n, S), f32) @Vector(n, S) {
        const V = @Vector(n, S);
        return &struct {
            fn f(a: V, b: V, t: f32) V {
                const st: S = @floatCast(t);
                const tt: V = @splat(st);
                return a + (b - a) * tt;
            }
        }.f;
    }

    /// Delegates to `R.slerp` with progress converted to its scalar type.
    pub fn slerp(comptime R: type) *const fn (R, R, f32) R {
        return &struct {
            fn f(a: R, b: R, t: f32) R {
                return R.slerp(a, b, @floatCast(t));
            }
        }.f;
    }

    /// Delegates to `V.slerp`, which is fallible on parity. The interpolator
    /// rejects mismatched endpoints in `set`, so this returns `a` defensively.
    pub fn versor(comptime V: type) *const fn (V, V, f32) V {
        return &struct {
            fn f(a: V, b: V, t: f32) V {
                return V.slerp(a, b, @floatCast(t)) orelse a;
            }
        }.f;
    }
};

// ---------------------------------------------------------------------------
// Type aliases — declarative definitions over common types
// ---------------------------------------------------------------------------

// Scalar
pub const Interp = InterpType(f32, f32, Blend.scalar(f32), .{});
pub const Interpd = InterpType(f64, f64, Blend.scalar(f64), .{});

/// Vector interpolator over `@Vector(n, Scalar)`, taking components in `init`
/// like `InterpVec2..4`.
pub fn InterpVecType(comptime n: comptime_int, comptime Scalar: type, comptime options: InterpOptions) type {
    return Interpolator(@Vector(n, Scalar), Scalar, Blend.vector(n, Scalar), options.easing, null, true);
}

// Vector (f32)
pub const InterpVec2 = InterpVecType(2, f32, .{});
pub const InterpVec3 = InterpVecType(3, f32, .{});
pub const InterpVec4 = InterpVecType(4, f32, .{});

// Vector (f64)
pub const InterpVec2d = InterpVecType(2, f64, .{});
pub const InterpVec3d = InterpVecType(3, f64, .{});
pub const InterpVec4d = InterpVecType(4, f64, .{});

// Rotation (f32)
pub const InterpRot2 = InterpType(linalg.Rot2Type(f32), f32, Blend.slerp(linalg.Rot2Type(f32)), .{});
pub const InterpRot3 = InterpType(linalg.Rot3Type(f32), f32, Blend.slerp(linalg.Rot3Type(f32)), .{});

// Rotation (f64)
pub const InterpRot2d = InterpType(linalg.Rot2Type(f64), f64, Blend.slerp(linalg.Rot2Type(f64)), .{});
pub const InterpRot3d = InterpType(linalg.Rot3Type(f64), f64, Blend.slerp(linalg.Rot3Type(f64)), .{});

// Versor (f32) — interpolation within same parity (slerp or reflection)
fn VersorInterpolator(comptime V: type, comptime Time: type, comptime options: InterpOptions) type {
    const Check = struct {
        fn sameParity(a: V, b: V) bool {
            return a.parity == b.parity;
        }
    };
    return Interpolator(V, Time, Blend.versor(V), options.easing, &Check.sameParity, false);
}

pub const InterpVersor2 = VersorInterpolator(linalg.Versor2Type(f32), f32, .{});
pub const InterpVersor3 = VersorInterpolator(linalg.Versor3Type(f32), f32, .{});

// Versor (f64)
pub const InterpVersor2d = VersorInterpolator(linalg.Versor2Type(f64), f64, .{});
pub const InterpVersor3d = VersorInterpolator(linalg.Versor3Type(f64), f64, .{});

// ---------------------------------------------------------------------------
// Easing functions
// ---------------------------------------------------------------------------

/// Always returns 1, so `get` samples the blend at its endpoint even before
/// the duration has elapsed.
pub fn none(_: f32) f32 {
    return 1.0;
}

/// Identity easing — no curve applied; `t` passes through unchanged.
pub fn linear(t: f32) f32 {
    return t;
}

/// Quadratic ease-in: slow start, fast finish. Rate of change begins at zero.
pub fn easeInQuad(t: f32) f32 {
    return t * t;
}

/// Quadratic ease-out: fast start, slow finish. Rate of change ends at zero.
pub fn easeOutQuad(t: f32) f32 {
    return 1.0 - (1.0 - t) * (1.0 - t);
}

/// Quadratic ease-in-out: slow at both ends, fastest in the middle.
pub fn easeInOutQuad(t: f32) f32 {
    if (t < 0.5) {
        return 2.0 * t * t;
    }
    const u = -2.0 * t + 2.0;
    return 1.0 - u * u / 2.0;
}

/// Cubic ease-in: stronger acceleration than quadratic.
pub fn easeInCubic(t: f32) f32 {
    return t * t * t;
}

/// Cubic ease-out: stronger deceleration than quadratic.
pub fn easeOutCubic(t: f32) f32 {
    const u = 1.0 - t;
    return 1.0 - u * u * u;
}

/// Cubic ease-in-out: smooth S-curve with zero velocity at both endpoints.
pub fn easeInOutCubic(t: f32) f32 {
    if (t < 0.5) {
        return 4.0 * t * t * t;
    }
    const u = -2.0 * t + 2.0;
    return 1.0 - u * u * u / 2.0;
}

/// Sinusoidal ease-in: based on `1 - cos(t * π/2)`. Gentler than quadratic.
pub fn easeInSine(t: f32) f32 {
    return 1.0 - @cos(t * math.pi / 2.0);
}

/// Sinusoidal ease-out: based on `sin(t * π/2)`. Gentler than quadratic.
pub fn easeOutSine(t: f32) f32 {
    return @sin(t * math.pi / 2.0);
}

/// Sinusoidal ease-in-out: cosine-based S-curve, the smoothest standard option.
pub fn easeInOutSine(t: f32) f32 {
    return -((@cos(math.pi * t) - 1.0) / 2.0);
}

/// Cubic Hermite S-curve: `3t² - 2t³`. Equivalent to GLSL `smoothstep`.
/// Zero first-derivative at endpoints; good default for most UI transitions.
pub fn smoothstep(t: f32) f32 {
    return t * t * (3.0 - 2.0 * t);
}

/// Ken Perlin's improved smoothstep: `6t⁵ - 15t⁴ + 10t³`.
/// Also has zero second-derivative at endpoints, eliminating visible curvature discontinuities.
pub fn smootherstep(t: f32) f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

// ===========================================================================
// Tests
// ===========================================================================

const tolerance: f32 = 1e-6;

// -- Scalar tests --

test "init returns initial value at any time" {
    const v = Interp.init(5.0);
    try expectApproxEqAbs(5.0, v.get(0.0), tolerance);
    try expectApproxEqAbs(5.0, v.get(1.0), tolerance);
    try expectApproxEqAbs(5.0, v.get(100.0), tolerance);
}

test "linear interpolation start, mid, end" {
    var v = Interp.init(0.0);
    try v.set(10.0, 0.0);
    try v.setDuration(1.0);

    try expectApproxEqAbs(0.0, v.get(0.0), tolerance);
    try expectApproxEqAbs(5.0, v.get(0.5), tolerance);
    try expectApproxEqAbs(10.0, v.get(1.0), tolerance);
    // Past duration returns end
    try expectApproxEqAbs(10.0, v.get(2.0), tolerance);
}

test "mid-transition retarget has no discontinuity" {
    var v = Interp.init(0.0);
    try v.set(10.0, 0.0);
    try v.setDuration(1.0);

    // At t=0.5, value should be 5.0
    const mid_value = v.get(0.5);
    try expectApproxEqAbs(5.0, mid_value, tolerance);

    // Retarget to 20.0 at t=0.5
    try v.set(20.0, 0.5);
    try v.setDuration(1.0);

    // Immediately after retarget, value should still be 5.0
    try expectApproxEqAbs(5.0, v.get(0.5), tolerance);
    // Halfway through new transition
    try expectApproxEqAbs(12.5, v.get(1.0), tolerance);
    // End of new transition
    try expectApproxEqAbs(20.0, v.get(1.5), tolerance);
}

test "InterpVecType takes components and applies the easing curve" {
    const Eased = InterpVecType(3, f32, .{ .easing = &easeInQuad });
    var v = Eased.init(0, 0, 0);
    try v.set(.{ 10, 20, 30 }, 0.0);
    try v.setDuration(1.0);
    try expectApproxEqAbs(@as(f32, 2.5), v.get(0.5)[0], tolerance);
    try expectApproxEqAbs(@as(f32, 5.0), v.get(0.5)[1], tolerance);
}

test "easing is a type parameter" {
    const EasedInterp = InterpType(f32, f32, Blend.scalar(f32), .{ .easing = &easeInQuad });
    var v = EasedInterp.init(0.0);
    try v.set(10.0, 0.0);
    try v.setDuration(1.0);

    // easeInQuad(0.5) = 0.25, so value = 0 + 10 * 0.25 = 2.5
    try expectApproxEqAbs(2.5, v.get(0.5), tolerance);
    var linear_interp = Interp.init(0.0);
    try linear_interp.set(10.0, 0.0);
    try linear_interp.setDuration(1.0);
    try expectApproxEqAbs(5.0, linear_interp.get(0.5), tolerance);
}

test "f64 variant works" {
    var v = Interpd.init(0.0);
    try v.set(10.0, 0.0);
    try v.setDuration(1.0);

    try expectApproxEqAbs(5.0, v.get(0.5), tolerance);
    try expectApproxEqAbs(10.0, v.get(1.0), tolerance);
}

test "isDone: scalar" {
    var v = Interp.init(0.0);
    try v.set(10.0, 0.0);
    try v.setDuration(1.0);

    try std.testing.expect(!v.isDone(0.5));
    try std.testing.expect(v.isDone(1.0));
    try std.testing.expect(v.isDone(2.0));
}

test "progress: scalar" {
    var v = Interp.init(0.0);
    try v.set(10.0, 0.0);
    try v.setDuration(2.0);

    try expectApproxEqAbs(@as(f32, 0.0), v.progress(0.0), tolerance);
    try expectApproxEqAbs(@as(f32, 0.5), v.progress(1.0), tolerance);
    try expectApproxEqAbs(@as(f32, 1.0), v.progress(2.0), tolerance);
    // Clamped past end
    try expectApproxEqAbs(@as(f32, 1.0), v.progress(5.0), tolerance);
}

// -- Vector tests --

test "InterpVec3: linear interpolation" {
    var v = InterpVec3.init(0, 0, 0);
    try v.set(.{ 10, 20, 30 }, 0.0);
    try v.setDuration(1.0);

    const mid = v.get(0.5);
    try expectApproxEqAbs(@as(f32, 5.0), mid[0], tolerance);
    try expectApproxEqAbs(@as(f32, 10.0), mid[1], tolerance);
    try expectApproxEqAbs(@as(f32, 15.0), mid[2], tolerance);

    const end = v.get(1.0);
    try expectApproxEqAbs(@as(f32, 10.0), end[0], tolerance);
    try expectApproxEqAbs(@as(f32, 20.0), end[1], tolerance);
    try expectApproxEqAbs(@as(f32, 30.0), end[2], tolerance);
}

test "InterpVec3: isDone" {
    var v = InterpVec3.init(0, 0, 0);
    try v.set(.{ 1, 1, 1 }, 0.0);
    try v.setDuration(0.5);

    try std.testing.expect(!v.isDone(0.25));
    try std.testing.expect(v.isDone(0.5));
}

test "InterpVec3: retarget preserves continuity" {
    var v = InterpVec3.init(0, 0, 0);
    try v.set(.{ 10, 10, 10 }, 0.0);
    try v.setDuration(1.0);

    // Retarget at t=0.5
    try v.set(.{ 20, 20, 20 }, 0.5);
    try v.setDuration(1.0);

    // Should be at (5,5,5) immediately after retarget
    const snap = v.get(0.5);
    try expectApproxEqAbs(@as(f32, 5.0), snap[0], tolerance);
    try expectApproxEqAbs(@as(f32, 5.0), snap[1], tolerance);

    // Should reach (20,20,20) at t=1.5
    const done = v.get(1.5);
    try expectApproxEqAbs(@as(f32, 20.0), done[0], tolerance);
    try expectApproxEqAbs(@as(f32, 20.0), done[1], tolerance);
}

test "InterpVec2: basic" {
    var v = InterpVec2.init(0, 0);
    try v.set(.{ 4, 8 }, 0.0);
    try v.setDuration(1.0);

    const mid = v.get(0.5);
    try expectApproxEqAbs(@as(f32, 2.0), mid[0], tolerance);
    try expectApproxEqAbs(@as(f32, 4.0), mid[1], tolerance);
}

test "InterpVec4: basic" {
    var v = InterpVec4.init(0, 0, 0, 0);
    try v.set(.{ 1, 2, 3, 4 }, 0.0);
    try v.setDuration(1.0);

    const end = v.get(1.0);
    try expectApproxEqAbs(@as(f32, 1.0), end[0], tolerance);
    try expectApproxEqAbs(@as(f32, 2.0), end[1], tolerance);
    try expectApproxEqAbs(@as(f32, 3.0), end[2], tolerance);
    try expectApproxEqAbs(@as(f32, 4.0), end[3], tolerance);
}

// -- Rotation tests --

test "InterpRot3: init returns identity at any time" {
    const Rot3 = linalg.Rot3Type(f32);
    const v = InterpRot3.init(Rot3.identity);
    const r = v.get(100.0);
    try expectApproxEqAbs(@as(f32, 1.0), r.a, tolerance);
    try expectApproxEqAbs(@as(f32, 0.0), r.b01, tolerance);
    try expectApproxEqAbs(@as(f32, 0.0), r.b02, tolerance);
    try expectApproxEqAbs(@as(f32, 0.0), r.b12, tolerance);
}

test "InterpRot3: endpoints are exact" {
    const Rot3 = linalg.Rot3Type(f32);
    const Vec3 = linalg.VecType(3, f32);
    const y_axis = Vec3.init(0, 1, 0);
    const r0 = Rot3.identity;
    const r1 = Rot3.fromAxisAngle(math.pi / 2.0, y_axis);

    var v = InterpRot3.init(r0);
    try v.set(r1, 0.0);
    try v.setDuration(1.0);

    // t=0: should be r0 (identity)
    const at_start = v.get(0.0);
    try expectApproxEqAbs(@as(f32, 1.0), at_start.a, 1e-4);

    // t=1: should be r1
    const at_end = v.get(1.0);
    try expectApproxEqAbs(r1.a, at_end.a, 1e-4);
    try expectApproxEqAbs(r1.b01, at_end.b01, 1e-4);
    try expectApproxEqAbs(r1.b02, at_end.b02, 1e-4);
    try expectApproxEqAbs(r1.b12, at_end.b12, 1e-4);
}

test "InterpRot3: midpoint produces valid slerp" {
    const Rot3 = linalg.Rot3Type(f32);
    const Vec3 = linalg.VecType(3, f32);
    const y_axis = Vec3.init(0, 1, 0);
    const r0 = Rot3.identity;
    const r1 = Rot3.fromAxisAngle(math.pi / 2.0, y_axis);

    var v = InterpRot3.init(r0);
    try v.set(r1, 0.0);
    try v.setDuration(1.0);

    const mid = v.get(0.5);

    // Must be unit length (valid slerp)
    const len_sq = mid.a * mid.a + mid.b01 * mid.b01 + mid.b02 * mid.b02 + mid.b12 * mid.b12;
    try expectApproxEqAbs(@as(f32, 1.0), len_sq, 1e-4);

    // Should be a 45° slerp (half of 90°)
    // cos(45°/2) = cos(π/8) ≈ 0.9239
    try expectApproxEqAbs(@as(f32, @cos(math.pi / 8.0)), mid.a, 1e-4);
}

test "InterpRot3: rotated vector at midpoint" {
    const Rot3 = linalg.Rot3Type(f32);
    const Vec3 = linalg.VecType(3, f32);
    const y_axis = Vec3.init(0, 1, 0);
    const r0 = Rot3.identity;
    const r1 = Rot3.fromAxisAngle(math.pi / 2.0, y_axis); // 90° around Y

    var v = InterpRot3.init(r0);
    try v.set(r1, 0.0);
    try v.setDuration(1.0);

    // Rotate +X by the midpoint (45° around Y)
    const mid = v.get(0.5);
    const x_axis = Vec3.init(1, 0, 0);
    const rotated = mid.rotate(x_axis);

    // 45° slerp of +X around Y → (cos45°, 0, -sin45°) ≈ (0.707, 0, -0.707)
    const c45: f32 = @cos(math.pi / 4.0);
    try expectApproxEqAbs(c45, rotated.v[0], 1e-4);
    try expectApproxEqAbs(@as(f32, 0.0), rotated.v[1], 1e-4);
    try expectApproxEqAbs(-c45, rotated.v[2], 1e-4);
}

test "InterpRot3: retarget preserves continuity" {
    const Rot3 = linalg.Rot3Type(f32);
    const Vec3 = linalg.VecType(3, f32);
    const y_axis = Vec3.init(0, 1, 0);
    const r0 = Rot3.identity;
    const r1 = Rot3.fromAxisAngle(math.pi / 2.0, y_axis);
    const r2 = Rot3.fromAxisAngle(math.pi, y_axis);

    var v = InterpRot3.init(r0);
    try v.set(r1, 0.0);
    try v.setDuration(1.0);

    // Sample at t=0.5 (45° slerp)
    const before = v.get(0.5);

    // Retarget to 180° at t=0.5
    try v.set(r2, 0.5);
    try v.setDuration(1.0);

    // Immediately after retarget: should be same slerp as before
    const after = v.get(0.5);
    try expectApproxEqAbs(before.a, after.a, 1e-4);
    try expectApproxEqAbs(before.b01, after.b01, 1e-4);
    try expectApproxEqAbs(before.b02, after.b02, 1e-4);
    try expectApproxEqAbs(before.b12, after.b12, 1e-4);

    // At t=1.5: should reach r2 (180°)
    const final = v.get(1.5);
    try expectApproxEqAbs(r2.a, final.a, 1e-4);
    try expectApproxEqAbs(r2.b01, final.b01, 1e-4);
    try expectApproxEqAbs(r2.b02, final.b02, 1e-4);
    try expectApproxEqAbs(r2.b12, final.b12, 1e-4);
}

test "InterpRot3: isDone and progress" {
    const Rot3 = linalg.Rot3Type(f32);
    const Vec3 = linalg.VecType(3, f32);
    const y_axis = Vec3.init(0, 1, 0);

    var v = InterpRot3.init(Rot3.identity);
    try v.set(Rot3.fromAxisAngle(math.pi, y_axis), 0.0);
    try v.setDuration(2.0);

    try std.testing.expect(!v.isDone(1.0));
    try std.testing.expect(v.isDone(2.0));
    try expectApproxEqAbs(@as(f32, 0.5), v.progress(1.0), tolerance);
    try expectApproxEqAbs(@as(f32, 1.0), v.progress(3.0), tolerance);
}

test "InterpRot2: 90 degree slerp" {
    const Rot2 = linalg.Rot2Type(f32);
    const r0 = Rot2.fromAngle(0);
    const r1 = Rot2.fromAngle(math.pi / 2.0);

    var v = InterpRot2.init(r0);
    try v.set(r1, 0.0);
    try v.setDuration(1.0);

    // At t=1, should match r1
    const at_end = v.get(1.0);
    try expectApproxEqAbs(r1.a, at_end.a, 1e-4);
    try expectApproxEqAbs(r1.b12, at_end.b12, 1e-4);
}

// -- Easing tests --

test "easing boundary values: f(0)=0, f(1)=1" {
    const fns = [_]*const fn (f32) f32{
        &linear,
        &easeInQuad,
        &easeOutQuad,
        &easeInOutQuad,
        &easeInCubic,
        &easeOutCubic,
        &easeInOutCubic,
        &easeInSine,
        &easeOutSine,
        &easeInOutSine,
        &smoothstep,
        &smootherstep,
    };

    for (fns) |f| {
        try expectApproxEqAbs(0.0, f(0.0), tolerance);
        try expectApproxEqAbs(1.0, f(1.0), tolerance);
    }
}

test "f64 timing clamps before start and stays active immediately before the deadline" {
    var v = Interpd.init(0);
    try v.set(10, 1);
    try std.testing.expectEqual(0, v.get(0.5));
    try std.testing.expect(!v.isDone(2.0 - 0x1p-30));
    try std.testing.expect(v.get(2.0 - 0x1p-30) < 10);
    try std.testing.expectEqual(10, v.get(2.0));
    try std.testing.expectError(error.InvalidDuration, v.setDuration(0));
    try std.testing.expectEqual(1, v.duration);
}

test "interpolation rejects mixed versor parity at retargeting" {
    const V = linalg.Versor2Type(f32);
    var v = InterpVersor2.init(V.identity);
    const reflection = V.fromReflection(linalg.VecType(2, f32).init(1, 0));
    try std.testing.expectError(error.IncompatibleEndpoints, v.set(reflection, 1));
    try std.testing.expectEqual(V.identity, v.get(2));
}

test "built-in vector constructors preserve existing values" {
    const value: @Vector(3, f64) = .{ 1.25, -2, 3 };
    const a = InterpVec3d.init(value[0], value[1], value[2]);
    const b = InterpVec3d.fromValue(value);
    try std.testing.expectEqual(a.get(0), b.get(0));
    try std.testing.expectEqual(value, b.get(0));

    const Generic = InterpType(@Vector(3, f64), f64, Blend.vector(3, f64), .{});
    try std.testing.expectEqual(value, Generic.init(value).get(0));
}
