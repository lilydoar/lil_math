//! Directions and orientations for discrete grids.

const directions = @import("dir.zig");

pub const DirSet2 = directions.DirSet2;
pub const DirSet4 = directions.DirSet4;
pub const DirSet6 = directions.DirSet6;
pub const DirSet8 = directions.DirSet8;
pub const DirSet26 = directions.DirSet26;

pub const Dir2 = directions.Dir2;
pub const Dir4 = directions.Dir4;
pub const Dir6 = directions.Dir6;
pub const Dir8 = directions.Dir8;
pub const Dir26 = directions.Dir26;

pub const Ori24 = directions.Ori24;

test {
    _ = directions;
}
