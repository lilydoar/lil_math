# lil_math

A Zig math library for games and simulations.

## Modules

- **`linalg`** — vectors, matrices, rotors, versors, mirrors, and transforms.
- **`geometry`** — rays, segments, axis-aligned bounding boxes, circles, and spheres.

For more specialized use:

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

Common `f32` vectors, matrices, rotors, transforms, and geometry primitives
are available directly. Access scalar variants, generic constructors, and
specialized types through their modules.

```zig
const math = @import("lil_math");
const v = math.Vec3.init(1, 2, 3);
const ray = math.Ray3.init(math.Vec3.zero, v);
const precise = math.linalg.Vec3d.init(1, 2, 3);
const north = math.grid.Dir4.north;
```

Vectors of one to four dimensions take components in `init`. Use `fromArray`
for an existing array, `unit(axis)` for a zero-based basis vector, and `dist`
or `distSqr` for Euclidean distance and squared distance. Built-in vector
interpolators also take components in `init` and accept an existing SIMD
vector via `fromValue`.

Square matrices default to `.col_major` storage. Both layouts use column-vector
multiplication. Binary matrix operations require matching types. Convert
explicitly with `toStorageOrder` when mixing layouts.

```zig
const RowMat4 = math.linalg.SquareMatTypeWithOptions(4, f32, .{ .storage_order = .row_major });
const model = RowMat4.translation(math.Vec3.init(2, 3, 4));
const point = model.transformPoint(math.Vec3.init(1, 0, 0));
const direction = model.transformDirection(math.Vec3.unit(0));
```

Use `projectPoint` for a checked perspective divide. An invalid homogeneous
coordinate or non-finite result returns `null`.

## Requirements

Zig 0.17.0+
