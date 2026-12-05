//! Vectors, matrices, rotations, reflections, and transforms.
//!
//! Conventions:
//!   - Right-handed coordinate system
//!   - Column vectors and column-major storage by default
//!   - Matrix-vector multiply: `M * v` (column on the right)
//!   - Projection depth maps to [0, 1] (Vulkan / Metal / SDL3 GPU)
//!   - Camera looks along -Z in view space; near/far are positive distances

pub const VecType = @import("vec.zig").VecType;
pub const SquareMatType = @import("mat.zig").SquareMatType;
pub const SquareMatTypeWithOptions = @import("mat.zig").SquareMatTypeWithOptions;
pub const MatOptions = @import("mat.zig").MatOptions;
pub const StorageOrder = @import("mat.zig").StorageOrder;
pub const Rotor2Type = @import("rotor.zig").Rotor2Type;
pub const Rotor3Type = @import("rotor.zig").Rotor3Type;
pub const Versor2Type = @import("versor.zig").Versor2Type;
pub const Versor3Type = @import("versor.zig").Versor3Type;
pub const Mirror2Type = @import("mirror.zig").Mirror2Type;
pub const Mirror3Type = @import("mirror.zig").Mirror3Type;
pub const TransformType = @import("transform.zig").TransformType;

pub const Vec2 = VecType(2, f32);
pub const Vec3 = VecType(3, f32);
pub const Vec4 = VecType(4, f32);

pub const Vec2d = VecType(2, f64);
pub const Vec3d = VecType(3, f64);
pub const Vec4d = VecType(4, f64);

pub const Vec2i = VecType(2, i32);
pub const Vec3i = VecType(3, i32);
pub const Vec4i = VecType(4, i32);

pub const Vec2u = VecType(2, u32);
pub const Vec3u = VecType(3, u32);
pub const Vec4u = VecType(4, u32);

pub const Mat2 = SquareMatType(2, f32);
pub const Mat3 = SquareMatType(3, f32);
pub const Mat4 = SquareMatType(4, f32);

pub const Mat2d = SquareMatType(2, f64);
pub const Mat3d = SquareMatType(3, f64);
pub const Mat4d = SquareMatType(4, f64);

pub const Rot2 = Rotor2Type(f32);
pub const Rot3 = Rotor3Type(f32);

pub const Rot2d = Rotor2Type(f64);
pub const Rot3d = Rotor3Type(f64);

pub const Mirror2 = Mirror2Type(f32);
pub const Mirror3 = Mirror3Type(f32);

pub const Mirror2d = Mirror2Type(f64);
pub const Mirror3d = Mirror3Type(f64);

pub const Transform = TransformType(f32);
pub const Transformd = TransformType(f64);

pub const Versor2 = Versor2Type(f32);
pub const Versor3 = Versor3Type(f32);

pub const Versor2d = Versor2Type(f64);
pub const Versor3d = Versor3Type(f64);

test {
    _ = @import("vec.zig");
    _ = @import("mat.zig");
    _ = @import("rotor.zig");
    _ = @import("versor.zig");
    _ = @import("mirror.zig");
    _ = @import("transform.zig");
}
