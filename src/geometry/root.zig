//! Rays, line segments, axis-aligned bounding boxes, and spheres.
//!
//! Each type takes a dimension and a scalar type. Rays, segments, and boxes
//! can use integer coordinates. Operations with float-specific requirements
//! document them at the declaration. Spheres require float coordinates.
//!
//! Solid `intersectRay` queries return the interval on the forward ray.
//! Use `intersectLine` for signed entry and exit parameters.

pub const HitIntervalType = @import("hit_interval.zig").HitIntervalType;
pub const RayType = @import("ray.zig").RayType;
pub const SegmentType = @import("segment.zig").SegmentType;
pub const AabbType = @import("aabb.zig").AabbType;
pub const SphereType = @import("sphere.zig").SphereType;

pub const Ray2 = RayType(2, f32);
pub const Ray3 = RayType(3, f32);
pub const Ray2d = RayType(2, f64);
pub const Ray3d = RayType(3, f64);

pub const Segment2 = SegmentType(2, f32);
pub const Segment3 = SegmentType(3, f32);
pub const Segment2d = SegmentType(2, f64);
pub const Segment3d = SegmentType(3, f64);

pub const Aabb2 = AabbType(2, f32);
pub const Aabb3 = AabbType(3, f32);
pub const Aabb2d = AabbType(2, f64);
pub const Aabb3d = AabbType(3, f64);

pub const Circle = SphereType(2, f32);
pub const Circle2d = SphereType(2, f64);
pub const Sphere = SphereType(3, f32);
pub const Sphere3d = SphereType(3, f64);

test {
    _ = @import("ray.zig");
    _ = @import("segment.zig");
    _ = @import("aabb.zig");
    _ = @import("sphere.zig");
}
