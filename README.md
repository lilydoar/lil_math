# lil_math

A Zig math library for games and simulations.

## Modules

- **`linalg`** — vectors, matrices, rotors, versors, mirrors, and transforms.
- **`geometry`** — rays, segments, axis-aligned bounding boxes, circles, and spheres.

For more specialized uses:

- **`grid`** — directions, direction sets, and cube orientations.
- **`interp`** — animated values with configurable easing.
- **`halfedge`** — connectivity for manifold meshes.

## Installation

Add to your `build.zig.zon`:

```
zig fetch --save=lil_math git+https://github.com/lilydoar/lil_math#<commit>
```

In `build.zig`:

```zig
const lil_math = b.dependency("lil_math", .{});
exe.root_module.addImport("lil_math", lil_math.module("lil_math"));
```

## Usage

Vectors of one to four dimensions are built from components:

```zig
const std = @import("std");
const math = @import("lil_math");

const v = math.Vec3.init(1, 2, 3);
const n = v.normalize();
const d = v.dist(math.Vec3.zero);
```

Above four dimensions, `init` takes an array. Integer vectors support
arithmetic and `dot`; float-only operations like `normalize` are compile
errors.

Compose a transform with `Mat4` helpers, then apply it to a point:

```zig
const model = math.Mat4.translation(math.Vec3.init(2, 3, 4))
    .mul(math.Mat4.rotation(std.math.pi / 4.0, math.Vec3.unit(1)));

const world = model.transformPoint(v);
const direction = model.transformDirection(math.Vec3.unit(0)); // translation-free

// Column-major by default; the storage order is part of the matrix type.
const ColMat4 = math.linalg.MatTypeWithOptions(4, f32, .{});
const RowMat4 = math.linalg.MatTypeWithOptions(4, f32, .{ .storage_order = .row_major });
const row_major: RowMat4 = model.toStorageOrder(.row_major);
```

Matrices multiply column vectors (`M * v`), so `mul` applies the right operand
first.

Rotors rotate vectors directly, without building a matrix:

```zig
const rot = math.Rot3.fromAxisAngle(std.math.pi / 2.0, math.Vec3.unit(2));
const rotated = rot.rotate(v);
```

Rotors are the geometric-algebra form of a rotation, quaternion-equivalent in
3D. `toMat4` converts one for matrix pipelines.

Cast a ray at a box or sphere:

```zig
const box = math.Aabb3.init(math.Vec3.init(-1, -1, -1), math.Vec3.init(1, 1, 1));
const sphere = math.Sphere.init(math.Vec3.zero, 1);
const ray = math.Ray3.init(math.Vec3.zero, math.Vec3.unit(0));

const hit = box.intersectRay(ray) orelse return error.Miss;   // { 0, 1 }, inside
const line = box.intersectLine(ray).?;                        // { -1, 1 }, signed
const t = sphere.intersectsRay(ray) orelse return error.Miss; // 0
```

`Circle`, `Aabb2`, and `Segment2` are the 2D forms.

Interpolate a value over time:

```zig
var pos = math.interp.InterpVec3.init(0, 0, 0);
try pos.setDuration(0.5);
try pos.set(.{ 10, 0, 0 }, 0.0); // target, start time
const mid = pos.get(0.25);       // { 5, 0, 0 }

try pos.set(.{ 20, 0, 0 }, 0.25); // retargets from `mid`, no jump

// The easing curve is part of the type.
const Eased = math.interp.InterpVecType(3, f32, .{ .easing = &math.interp.easeInQuad });

var spin = math.interp.InterpRot3.init(math.Rot3.identity);
try spin.setDuration(1.0);
try spin.set(rot, 0.0); // slerp
```

Scalar variants and generic constructors live in `linalg` and `geometry`:

```zig
const precise = math.linalg.Vec3d.init(1, 2, 3);
const V = math.linalg.VecType(3, f64);
```

`grid` and `halfedge` cover grid directions and mesh topology.

## Requirements

Zig 0.17.0+
