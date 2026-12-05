//! Math types for games and simulations.
//!
//! Common `f32` types are available at the root. Use `linalg` and `geometry`
//! for generic constructors, other scalar types, and specialized operations.
//! Use `grid`, `interp`, and `halfedge` for grid directions, animated values,
//! and mesh topology.

pub const linalg = @import("linalg/root.zig");
pub const geometry = @import("geometry/root.zig");
pub const grid = @import("grid/root.zig");
pub const interp = @import("interp.zig");
pub const halfedge = @import("halfedge.zig");

pub const Vec2 = linalg.Vec2;
pub const Vec3 = linalg.Vec3;
pub const Vec4 = linalg.Vec4;

pub const Mat2 = linalg.Mat2;
pub const Mat3 = linalg.Mat3;
pub const Mat4 = linalg.Mat4;

pub const Rot2 = linalg.Rot2;
pub const Rot3 = linalg.Rot3;
pub const Transform2 = linalg.Transform2;
pub const Transform3 = linalg.Transform3;

pub const Ray2 = geometry.Ray2;
pub const Ray3 = geometry.Ray3;
pub const Segment2 = geometry.Segment2;
pub const Segment3 = geometry.Segment3;
pub const Aabb2 = geometry.Aabb2;
pub const Aabb3 = geometry.Aabb3;
pub const Circle = geometry.Circle;
pub const Sphere = geometry.Sphere;

test {
    _ = linalg;
    _ = geometry;
    _ = grid;
    _ = interp;
    _ = halfedge;
}
