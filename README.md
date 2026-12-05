# lil_math

A Zig math library for games and simulations.

## Modules

- **`linalg`** — vectors, matrices, rotors, versors, mirrors, and transforms.
  Common floating-point aliases such as `Vec3` and `Mat4` use `f32`, with
  a `d` suffix for `f64`. Vectors also have `i` and `u` aliases for `i32` and `u32`.
- **`geometry`** — rays, segments, axis-aligned bounding boxes, circles, and spheres.

For more specialized use:

- **`grid`** — directions, direction sets, and cube orientations.
- **`interp`** — animated values with configurable easing.
- **`halfedge`** — connectivity for manifold meshes.

## Usage

Add to your `build.zig.zon`:

```
zig fetch --save=lil_math git+https://github.com/lilydoar/lil_math#<commit>
```

In `build.zig`:

```zig
const lil_math = b.dependency("lil_math", .{});
exe.root_module.addImport("lil_math", lil_math.module("lil_math"));
```

Common `f32` vectors, matrices, rotors, transforms, and geometry primitives
are available directly. Access scalar variants, generic constructors, and
specialized types through their modules.

```zig
const math = @import("lil_math");
const v = math.Vec3.init(.{ 1, 2, 3 });
const ray = math.Ray3.init(math.Vec3.zero, v);
const precise = math.linalg.Vec3d.init(.{ 1, 2, 3 });
const north = math.grid.Dir4.north;
```

## Requirements

Zig 0.17.0+
