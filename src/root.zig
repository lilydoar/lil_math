//! Math types for games and simulations.
//!
//! Import `lil_math` to use the common aliases and generic type constructors.
//! The floating-point aliases use `f32` by default. A `d` suffix selects `f64`.
//!
//! ## Type families
//!
//! - **Vectors and matrices** — `Vec2`, `Vec3`, `Vec4`, `Mat2`, `Mat3`, and `Mat4`.
//!   Vector aliases ending in `i` or `u` use `i32` or `u32`, respectively.
//!   Use `VecType` or `MatType` to specify the dimension and scalar type.
//! - **Rotations and reflections** — `Rot2` and `Rot3` represent rotations.
//!   `Versor2` and `Versor3` also represent reflections. `Mirror2` and `Mirror3`
//!   reflect across a line or plane with an optional offset. Use `Mirror2Type`
//!   or `Mirror3Type` to specify the scalar type.
//! - **Transforms** — `Transform` converts translation, rotation, and scale to `Mat4`.
//! - **Geometry** — `Ray2`, `Ray3`, `Segment2`, `Segment3`, `Aabb2`, `Aabb3`,
//!   `Circle`, and `Sphere`.
//! - **Grid directions and orientations** — `Dir2`, `Dir4`, `Dir8`, `Dir6`, and
//!   `Dir26`, with corresponding `DirSet` types. `Ori24` represents the 24
//!   rotations of a cube.
//! - **Interpolation** — `Interp` and its vector, rotor, and versor variants.
//!   The `interp` namespace provides easing functions.
//! - **Mesh topology** — `HalfEdgeMesh` and its half-edge, vertex, and face IDs.

const linalg = @import("linalg.zig");
const direction = @import("dir.zig");
const halfedge = @import("halfedge.zig");
pub const interp = @import("interp.zig");

pub const Vec2 = linalg.VecType(2, f32);
pub const Vec3 = linalg.VecType(3, f32);
pub const Vec4 = linalg.VecType(4, f32);

pub const Vec2d = linalg.VecType(2, f64);
pub const Vec3d = linalg.VecType(3, f64);
pub const Vec4d = linalg.VecType(4, f64);

pub const Vec2i = linalg.VecType(2, i32);
pub const Vec3i = linalg.VecType(3, i32);
pub const Vec4i = linalg.VecType(4, i32);

pub const Vec2u = linalg.VecType(2, u32);
pub const Vec3u = linalg.VecType(3, u32);
pub const Vec4u = linalg.VecType(4, u32);

pub const Mat2 = linalg.MatType(2, f32);
pub const Mat3 = linalg.MatType(3, f32);
pub const Mat4 = linalg.MatType(4, f32);

pub const Mat2d = linalg.MatType(2, f64);
pub const Mat3d = linalg.MatType(3, f64);
pub const Mat4d = linalg.MatType(4, f64);

pub const Rot2 = linalg.Rotor2Type(f32);
pub const Rot3 = linalg.Rotor3Type(f32);

pub const Rot2d = linalg.Rotor2Type(f64);
pub const Rot3d = linalg.Rotor3Type(f64);

const geometry = @import("geometry.zig");

pub const Ray2 = geometry.RayType(2, f32);
pub const Ray3 = geometry.RayType(3, f32);

pub const Ray2d = geometry.RayType(2, f64);
pub const Ray3d = geometry.RayType(3, f64);

pub const Segment2 = geometry.SegmentType(2, f32);
pub const Segment3 = geometry.SegmentType(3, f32);

pub const Segment2d = geometry.SegmentType(2, f64);
pub const Segment3d = geometry.SegmentType(3, f64);

pub const Aabb2 = geometry.AabbType(2, f32);
pub const Aabb3 = geometry.AabbType(3, f32);

pub const Aabb2d = geometry.AabbType(2, f64);
pub const Aabb3d = geometry.AabbType(3, f64);

pub const Circle = geometry.SphereType(2, f32);
pub const Sphere = geometry.SphereType(3, f32);

pub const Circled = geometry.SphereType(2, f64);
pub const Sphered = geometry.SphereType(3, f64);

pub const Dir2 = direction.Dir2;
pub const Dir4 = direction.Dir4;
pub const Dir8 = direction.Dir8;
pub const Dir6 = direction.Dir6;
pub const Dir26 = direction.Dir26;

pub const DirSet2 = direction.DirSetType(direction.Dir2);
pub const DirSet4 = direction.DirSetType(direction.Dir4);
pub const DirSet8 = direction.DirSetType(direction.Dir8);
pub const DirSet6 = direction.DirSetType(direction.Dir6);
pub const DirSet26 = direction.DirSetType(direction.Dir26);

pub const Ori24 = direction.Ori24;

pub const DirSetType = direction.DirSetType;

pub const HalfEdgeMesh = halfedge.HalfEdgeMesh;
pub const HalfEdgeId = halfedge.HalfEdgeId;
pub const VertexId = halfedge.VertexId;
pub const FaceId = halfedge.FaceId;

pub const Interp = interp.Interp;
pub const Interpd = interp.Interpd;
pub const Interp2 = interp.Interp2;
pub const Interp3 = interp.Interp3;
pub const Interp4 = interp.Interp4;
pub const Interp2d = interp.Interp2d;
pub const Interp3d = interp.Interp3d;
pub const Interp4d = interp.Interp4d;
pub const InterpRot2 = interp.InterpRot2;
pub const InterpRot3 = interp.InterpRot3;
pub const InterpRot2d = interp.InterpRot2d;
pub const InterpRot3d = interp.InterpRot3d;
pub const InterpVersor2 = interp.InterpVersor2;
pub const InterpVersor3 = interp.InterpVersor3;
pub const InterpVersor2d = interp.InterpVersor2d;
pub const InterpVersor3d = interp.InterpVersor3d;
pub const Blend = interp.Blend;

pub const Mirror2 = linalg.Mirror2Type(f32);
pub const Mirror3 = linalg.Mirror3Type(f32);

pub const Mirror2d = linalg.Mirror2Type(f64);
pub const Mirror3d = linalg.Mirror3Type(f64);

pub const Mirror2Type = linalg.Mirror2Type;
pub const Mirror3Type = linalg.Mirror3Type;

pub const Transform = linalg.TransformType(f32);
pub const Transformd = linalg.TransformType(f64);
pub const TransformType = linalg.TransformType;

pub const VecType = linalg.VecType;
pub const MatType = linalg.MatType;
pub const Rotor2Type = linalg.Rotor2Type;
pub const Rotor3Type = linalg.Rotor3Type;

pub const Versor2 = linalg.Versor2Type(f32);
pub const Versor3 = linalg.Versor3Type(f32);

pub const Versor2d = linalg.Versor2Type(f64);
pub const Versor3d = linalg.Versor3Type(f64);

pub const Versor2Type = linalg.Versor2Type;
pub const Versor3Type = linalg.Versor3Type;
pub const RayType = geometry.RayType;
pub const SegmentType = geometry.SegmentType;
pub const AabbType = geometry.AabbType;
pub const SphereType = geometry.SphereType;
pub const InterpType = interp.InterpType;

test {
    _ = @import("dir.zig");
    _ = @import("geometry.zig");
    _ = @import("halfedge.zig");
    _ = @import("interp.zig");
    _ = @import("linalg.zig");
}
