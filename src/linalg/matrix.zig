const std = @import("std");
const math = std.math;
const requireNumeric = @import("scalar.zig").requireNumeric;
const VecType = @import("vector.zig").VecType;

/// Whether the stored vectors contain columns or rows.
pub const StorageOrder = enum { col_major, row_major };

pub const MatOptions = struct {
    storage_order: StorageOrder = .col_major,
};

/// Generic N×N square matrix with column-major storage.
pub fn MatType(comptime n: comptime_int, comptime Scalar: type) type {
    return MatTypeWithOptions(n, Scalar, .{});
}

/// Generic N×N square matrix with configurable storage and column-vector algebra.
/// Binary operations require matching storage orders. Use `toStorageOrder`
/// to convert between layouts.
pub fn MatTypeWithOptions(comptime n: comptime_int, comptime Scalar: type, comptime options: MatOptions) type {
    requireNumeric(Scalar);
    if (n <= 0) @compileError("dimension must be positive");
    const ColVec = @Vector(n, Scalar);
    const is_float = @typeInfo(Scalar) == .float;

    return struct {
        const Self = @This();

        /// Matrix dimension (`n` for an n×n matrix).
        pub const dim = n;
        /// Column vector type (`VecType(n, Scalar)`).
        pub const Col = VecType(n, Scalar);

        /// Order of the stored major vectors.
        pub const storage_order = options.storage_order;

        /// Major-vector storage. Use `get` and `set` to address elements by row and column.
        m: [n]ColVec,

        /// The zero matrix (all elements zero).
        pub const zero = Self{ .m = @splat(@as(ColVec, @splat(0))) };

        /// The identity matrix.
        pub const identity = id: {
            var m: [n]ColVec = @splat(@as(ColVec, @splat(0)));
            for (0..n) |i| {
                m[i] = @splat(0);
                m[i][i] = 1;
            }
            break :id Self{ .m = m };
        };

        /// Constructs a matrix from its column vectors.
        pub inline fn fromCols(cols: [n]Col) Self {
            var columns: [n]ColVec = undefined;
            inline for (0..n) |c| columns[c] = cols[c].v;
            return fromColumnVectors(columns);
        }

        /// Constructs a matrix from scalar rows in mathematical order.
        pub inline fn fromRows(rows: [n][n]Scalar) Self {
            return fromArray(rows, .row_major);
        }

        /// Constructs a matrix from scalar arrays in the given storage order.
        pub fn fromArray(values: [n][n]Scalar, comptime order: StorageOrder) Self {
            var majors: [n]ColVec = undefined;
            for (values, 0..) |major, i| majors[i] = major;
            return .{ .m = if (order == storage_order) majors else transposeVectors(majors) };
        }

        /// Returns scalar arrays in the requested order, without SIMD lane padding.
        pub fn toArray(self: Self, comptime order: StorageOrder) [n][n]Scalar {
            const majors = if (order == storage_order) self.m else transposeVectors(self.m);
            var values: [n][n]Scalar = undefined;
            for (majors, 0..) |major, i| values[i] = major;
            return values;
        }

        /// Changes storage order while preserving the mathematical matrix.
        pub fn toStorageOrder(self: Self, comptime order: StorageOrder) MatTypeWithOptions(n, Scalar, .{ .storage_order = order }) {
            return .{ .m = if (order == storage_order) self.m else transposeVectors(self.m) };
        }

        /// Returns the element at row `r`, column `c` regardless of storage order.
        pub inline fn get(self: Self, r: usize, c: usize) Scalar {
            return if (storage_order == .col_major)
                @as([n]Scalar, self.m[c])[r]
            else
                @as([n]Scalar, self.m[r])[c];
        }

        /// Sets the element at row `r`, column `c` regardless of storage order.
        pub inline fn set(self: *Self, r: usize, c: usize, value: Scalar) void {
            const major = if (storage_order == .col_major) c else r;
            const minor = if (storage_order == .col_major) r else c;
            var components: [n]Scalar = self.m[major];
            components[minor] = value;
            self.m[major] = components;
        }

        /// Returns column `c` as a vector.
        pub inline fn col(self: Self, c: usize) Col {
            if (storage_order == .col_major) return .{ .v = self.m[c] };
            var components: [n]Scalar = undefined;
            inline for (0..n) |r| components[r] = self.get(r, c);
            return Col.fromArray(components);
        }

        /// Returns row `r` as a vector.
        pub inline fn row(self: Self, r: usize) Col {
            if (storage_order == .row_major) return .{ .v = self.m[r] };
            var components: [n]Scalar = undefined;
            inline for (0..n) |c| components[c] = self.get(r, c);
            return Col.fromArray(components);
        }

        fn fromColumnVectors(columns: [n]ColVec) Self {
            return .{ .m = if (storage_order == .col_major) columns else transposeVectors(columns) };
        }

        fn columnVectors(self: Self) [n]ColVec {
            return if (storage_order == .col_major) self.m else transposeVectors(self.m);
        }

        fn transposeVectors(majors: [n]ColVec) [n]ColVec {
            var result: [n]ColVec = undefined;
            inline for (0..n) |i| {
                inline for (0..n) |j| {
                    result[i][j] = majors[j][i];
                }
            }
            return result;
        }

        /// Component-wise addition.
        pub inline fn add(a: Self, b: Self) Self {
            var result: [n]ColVec = undefined;
            inline for (0..n) |c| {
                result[c] = a.m[c] + b.m[c];
            }
            return .{ .m = result };
        }

        /// Component-wise subtraction.
        pub inline fn sub(a: Self, b: Self) Self {
            var result: [n]ColVec = undefined;
            inline for (0..n) |c| {
                result[c] = a.m[c] - b.m[c];
            }
            return .{ .m = result };
        }

        /// Multiplies every element by scalar `s`.
        pub inline fn scale(a: Self, s: Scalar) Self {
            var result: [n]ColVec = undefined;
            inline for (0..n) |c| {
                result[c] = a.m[c] * @as(ColVec, @splat(s));
            }
            return .{ .m = result };
        }

        /// Component-wise negation.
        pub inline fn neg(a: Self) Self {
            if (@typeInfo(Scalar) == .int and @typeInfo(Scalar).int.signedness == .unsigned)
                @compileError("neg requires a signed or float scalar");
            var result: [n]ColVec = undefined;
            inline for (0..n) |c| {
                result[c] = -a.m[c];
            }
            return .{ .m = result };
        }

        /// Returns the matrix product `a * b` (standard linear-algebraic order).
        /// Applies `b`'s transform first, then `a`'s when used with column vectors.
        pub inline fn mul(a: Self, b: Self) Self {
            var columns: [n]ColVec = undefined;
            inline for (0..n) |c| {
                columns[c] = a.mulVec(b.col(c)).v;
            }
            return fromColumnVectors(columns);
        }

        /// Multiplies the matrix by column vector `v` on the right (`M * v`).
        pub inline fn mulVec(a: Self, v: Col) Col {
            var result: ColVec = @splat(0);
            if (storage_order == .col_major) {
                inline for (0..n) |c| {
                    result += a.m[c] * @as(ColVec, @splat(v.v[c]));
                }
            } else {
                inline for (0..n) |r| {
                    inline for (0..n) |c| result[r] += a.m[r][c] * v.v[c];
                }
            }
            return .{ .v = result };
        }

        /// Returns the transpose in the same storage order.
        pub inline fn transpose(self: Self) Self {
            return .{ .m = transposeVectors(self.m) };
        }

        /// Applies an affine matrix to a point with homogeneous component 1.
        /// Available for 3×3 and 4×4 floating-point matrices.
        pub fn transformPoint(self: Self, point: VecType(n - 1, Scalar)) VecType(n - 1, Scalar) {
            return VecType(n - 1, Scalar).fromArray(self.mulHomogeneous(point, 1)[0 .. n - 1].*);
        }

        /// Applies the linear part of an affine matrix to a direction.
        /// Available for 3×3 and 4×4 floating-point matrices.
        pub fn transformDirection(self: Self, direction: VecType(n - 1, Scalar)) VecType(n - 1, Scalar) {
            return VecType(n - 1, Scalar).fromArray(self.mulHomogeneous(direction, 0)[0 .. n - 1].*);
        }

        /// Applies the matrix to a point and divides by homogeneous `w`.
        /// Returns null if `w` is zero or non-finite, or if a result is non-finite.
        pub fn projectPoint(self: Self, point: VecType(n - 1, Scalar)) ?VecType(n - 1, Scalar) {
            const homogeneous = self.mulHomogeneous(point, 1);
            const w = homogeneous[n - 1];
            if (w == 0 or !math.isFinite(w)) return null;
            var result: [n - 1]Scalar = undefined;
            for (&result, homogeneous[0 .. n - 1]) |*coord, value| {
                coord.* = value / w;
                if (!math.isFinite(coord.*)) return null;
            }
            return VecType(n - 1, Scalar).fromArray(result);
        }

        fn mulHomogeneous(self: Self, value: VecType(n - 1, Scalar), w: Scalar) [n]Scalar {
            if ((n != 3 and n != 4) or !is_float)
                @compileError("homogeneous transforms require a 3x3 or 4x4 float matrix");
            return self.mulVec(Col.fromArray(value.toArray() ++ [1]Scalar{w})).toArray();
        }

        /// Compares elements for exact equality.
        pub fn eql(a: Self, b: Self) bool {
            for (a.m, b.m) |x, y| {
                if (!@reduce(.And, x == y)) return false;
            }
            return true;
        }

        /// Compares each element using the absolute tolerance.
        pub fn approxEql(a: Self, b: Self, tolerance: Scalar) bool {
            if (!is_float) @compileError("approxEql requires a float scalar");
            for (a.m, b.m) |a_col, b_col| {
                if (!(Col{ .v = a_col }).approxEql(.{ .v = b_col }, tolerance)) return false;
            }
            return true;
        }

        /// Returns the sum of the diagonal elements.
        pub inline fn trace(self: Self) Scalar {
            var sum: Scalar = 0;
            inline for (0..n) |i| {
                sum += self.m[i][i];
            }
            return sum;
        }

        /// Returns the determinant. Available for 2×2, 3×3, and 4×4 matrices.
        pub const det = switch (n) {
            2 => struct {
                fn f(self: Self) Scalar {
                    const m = self.columnVectors();
                    return m[0][0] * m[1][1] - m[1][0] * m[0][1];
                }
            }.f,
            3 => struct {
                fn f(self: Self) Scalar {
                    const m = self.columnVectors();
                    const c0 = m[1][1] * m[2][2] - m[2][1] * m[1][2];
                    const c1 = m[2][1] * m[0][2] - m[0][1] * m[2][2];
                    const c2 = m[0][1] * m[1][2] - m[1][1] * m[0][2];
                    return m[0][0] * c0 + m[1][0] * c1 + m[2][0] * c2;
                }
            }.f,
            4 => struct {
                fn f(self: Self) Scalar {
                    const m = self.columnVectors();
                    // 2x2 sub-determinants from column-pairs (0,1) and (2,3)
                    const s0 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
                    const s1 = m[0][0] * m[1][2] - m[0][2] * m[1][0];
                    const s2 = m[0][0] * m[1][3] - m[0][3] * m[1][0];
                    const s3 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
                    const s4 = m[0][1] * m[1][3] - m[0][3] * m[1][1];
                    const s5 = m[0][2] * m[1][3] - m[0][3] * m[1][2];

                    const c0 = m[2][0] * m[3][1] - m[2][1] * m[3][0];
                    const c1 = m[2][0] * m[3][2] - m[2][2] * m[3][0];
                    const c2 = m[2][0] * m[3][3] - m[2][3] * m[3][0];
                    const c3 = m[2][1] * m[3][2] - m[2][2] * m[3][1];
                    const c4 = m[2][1] * m[3][3] - m[2][3] * m[3][1];
                    const c5 = m[2][2] * m[3][3] - m[2][3] * m[3][2];

                    return s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0;
                }
            }.f,
            else => @compileError("det() is only defined for 2x2, 3x3, and 4x4 matrices"),
        };

        /// Returns null if the computed determinant is zero or non-finite,
        /// or if the inverse contains a non-finite element.
        ///
        /// Singularity is only detected exactly: a nearly singular matrix
        /// produces a finite inverse with large error rather than `null`.
        pub fn inverseChecked(self: Self) ?Self {
            if (!is_float) @compileError("inverseChecked requires a float scalar");
            // A single pass over the cofactors: `inv_det` doubles as the
            // singularity test, so `det()` is not recomputed here.
            const result = self.inverseWithDet();
            if (result.inv_det == 0 or !math.isFinite(result.inv_det)) return null;
            for (result.inverse.m) |column| {
                for (@as([n]Scalar, column)) |value| {
                    if (!math.isFinite(value)) return null;
                }
            }
            return result.inverse;
        }

        /// Inverse of a matrix computed from one set of cofactors, together
        /// with `inv_det = 1 / det`.
        const InverseResult = struct {
            inverse: Self,
            inv_det: Scalar,
        };

        fn inverseWithDet(self: Self) InverseResult {
            if (!is_float) @compileError("inverse() requires a float scalar type");
            return switch (n) {
                2 => blk: {
                    const m = self.columnVectors();
                    const inv_det = 1.0 / (m[0][0] * m[1][1] - m[1][0] * m[0][1]);
                    break :blk .{
                        .inverse = fromColumnVectors(.{
                            .{ m[1][1] * inv_det, -m[0][1] * inv_det },
                            .{ -m[1][0] * inv_det, m[0][0] * inv_det },
                        }),
                        .inv_det = inv_det,
                    };
                },
                3 => blk: {
                    const a = self.columnVectors();
                    // Column-0 cofactors (used for determinant)
                    const c00 = a[1][1] * a[2][2] - a[2][1] * a[1][2];
                    const c10 = a[2][0] * a[1][2] - a[1][0] * a[2][2];
                    const c20 = a[1][0] * a[2][1] - a[2][0] * a[1][1];

                    const inv_det = 1.0 / (a[0][0] * c00 + a[0][1] * c10 + a[0][2] * c20);

                    // Adjugate (cofactor transposed): result[col][row] = C(col,row) / det
                    break :blk .{
                        .inverse = fromColumnVectors(.{
                            .{
                                c00 * inv_det,
                                (a[2][1] * a[0][2] - a[0][1] * a[2][2]) * inv_det,
                                (a[0][1] * a[1][2] - a[1][1] * a[0][2]) * inv_det,
                            },
                            .{
                                c10 * inv_det,
                                (a[0][0] * a[2][2] - a[2][0] * a[0][2]) * inv_det,
                                (a[1][0] * a[0][2] - a[0][0] * a[1][2]) * inv_det,
                            },
                            .{
                                c20 * inv_det,
                                (a[2][0] * a[0][1] - a[0][0] * a[2][1]) * inv_det,
                                (a[0][0] * a[1][1] - a[1][0] * a[0][1]) * inv_det,
                            },
                        }),
                        .inv_det = inv_det,
                    };
                },
                4 => blk: {
                    const a = self.columnVectors();
                    // 2x2 sub-determinants from column-pairs (0,1) and (2,3)
                    const s0 = a[0][0] * a[1][1] - a[0][1] * a[1][0];
                    const s1 = a[0][0] * a[1][2] - a[0][2] * a[1][0];
                    const s2 = a[0][0] * a[1][3] - a[0][3] * a[1][0];
                    const s3 = a[0][1] * a[1][2] - a[0][2] * a[1][1];
                    const s4 = a[0][1] * a[1][3] - a[0][3] * a[1][1];
                    const s5 = a[0][2] * a[1][3] - a[0][3] * a[1][2];

                    const c0 = a[2][0] * a[3][1] - a[2][1] * a[3][0];
                    const c1 = a[2][0] * a[3][2] - a[2][2] * a[3][0];
                    const c2 = a[2][0] * a[3][3] - a[2][3] * a[3][0];
                    const c3 = a[2][1] * a[3][2] - a[2][2] * a[3][1];
                    const c4 = a[2][1] * a[3][3] - a[2][3] * a[3][1];
                    const c5 = a[2][2] * a[3][3] - a[2][3] * a[3][2];

                    const inv_det = 1.0 / (s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0);

                    break :blk .{
                        .inverse = fromColumnVectors(.{
                            .{
                                (a[1][1] * c5 - a[1][2] * c4 + a[1][3] * c3) * inv_det,
                                (-a[0][1] * c5 + a[0][2] * c4 - a[0][3] * c3) * inv_det,
                                (a[3][1] * s5 - a[3][2] * s4 + a[3][3] * s3) * inv_det,
                                (-a[2][1] * s5 + a[2][2] * s4 - a[2][3] * s3) * inv_det,
                            },
                            .{
                                (-a[1][0] * c5 + a[1][2] * c2 - a[1][3] * c1) * inv_det,
                                (a[0][0] * c5 - a[0][2] * c2 + a[0][3] * c1) * inv_det,
                                (-a[3][0] * s5 + a[3][2] * s2 - a[3][3] * s1) * inv_det,
                                (a[2][0] * s5 - a[2][2] * s2 + a[2][3] * s1) * inv_det,
                            },
                            .{
                                (a[1][0] * c4 - a[1][1] * c2 + a[1][3] * c0) * inv_det,
                                (-a[0][0] * c4 + a[0][1] * c2 - a[0][3] * c0) * inv_det,
                                (a[3][0] * s4 - a[3][1] * s2 + a[3][3] * s0) * inv_det,
                                (-a[2][0] * s4 + a[2][1] * s2 - a[2][3] * s0) * inv_det,
                            },
                            .{
                                (-a[1][0] * c3 + a[1][1] * c1 - a[1][2] * c0) * inv_det,
                                (a[0][0] * c3 - a[0][1] * c1 + a[0][2] * c0) * inv_det,
                                (-a[3][0] * s3 + a[3][1] * s1 - a[3][2] * s0) * inv_det,
                                (a[2][0] * s3 - a[2][1] * s1 + a[2][2] * s0) * inv_det,
                            },
                        }),
                        .inv_det = inv_det,
                    };
                },
                else => @compileError("inverse() is only defined for 2x2, 3x3, and 4x4 matrices"),
            };
        }

        /// Returns the matrix inverse via the adjugate method.
        /// Assumes that the matrix is non-singular (`det ≠ 0`).
        /// Available for 2×2, 3×3, and 4×4 float matrices.
        pub const inverse = if (!is_float)
            @compileError("inverse() requires a float scalar type")
        else struct {
            fn f(self: Self) Self {
                return self.inverseWithDet().inverse;
            }
        }.f;

        /// Counter-clockwise rotation matrix for the given `angle` in radians.
        ///
        /// - 2×2: pure rotation matrix.
        /// - 3×3: 2D rotation embedded in a homogeneous matrix (bottom-right element is 1).
        /// - 4×4: rotation around the given unit `axis` vector (Rodrigues' formula);
        ///   the translation column is left as identity.
        ///
        /// Assumes that `axis` is a unit vector (4×4 variant only).
        /// Only available for float matrices.
        pub const rotation = if (!is_float)
            @compileError("rotation() requires a float scalar type")
        else switch (n) {
            2 => struct {
                fn f(angle: Scalar) Self {
                    const c = @cos(angle);
                    const s = @sin(angle);
                    return fromColumnVectors(.{
                        .{ c, s },
                        .{ -s, c },
                    });
                }
            }.f,
            3 => struct {
                fn f(angle: Scalar) Self {
                    const c = @cos(angle);
                    const s = @sin(angle);
                    return fromColumnVectors(.{
                        .{ c, s, 0 },
                        .{ -s, c, 0 },
                        .{ 0, 0, 1 },
                    });
                }
            }.f,
            4 => struct {
                fn f(angle: Scalar, axis: VecType(3, Scalar)) Self {
                    const c = @cos(angle);
                    const s = @sin(angle);
                    const t = 1.0 - c;
                    const x = axis.v[0];
                    const y = axis.v[1];
                    const z = axis.v[2];
                    return fromColumnVectors(.{
                        .{ t * x * x + c, t * x * y + s * z, t * x * z - s * y, 0 },
                        .{ t * x * y - s * z, t * y * y + c, t * y * z + s * x, 0 },
                        .{ t * x * z + s * y, t * y * z - s * x, t * z * z + c, 0 },
                        .{ 0, 0, 0, 1 },
                    });
                }
            }.f,
            else => @compileError("rotation() is only defined for 2x2, 3x3, and 4x4 matrices"),
        };

        /// Translation matrix embedding a displacement vector.
        ///
        /// - 3×3: 2D homogeneous translation; takes a `Vec2`.
        /// - 4×4: 3D homogeneous translation; takes a `Vec3`.
        ///
        /// Directions (w = 0) are unaffected; points (w = 1) are displaced.
        /// Only available for float matrices.
        pub const translation = if (!is_float)
            @compileError("translation() requires a float scalar type")
        else switch (n) {
            3 => struct {
                fn f(v: VecType(2, Scalar)) Self {
                    return fromColumnVectors(.{
                        .{ 1, 0, 0 },
                        .{ 0, 1, 0 },
                        .{ v.v[0], v.v[1], 1 },
                    });
                }
            }.f,
            4 => struct {
                fn f(v: VecType(3, Scalar)) Self {
                    return fromColumnVectors(.{
                        .{ 1, 0, 0, 0 },
                        .{ 0, 1, 0, 0 },
                        .{ 0, 0, 1, 0 },
                        .{ v.v[0], v.v[1], v.v[2], 1 },
                    });
                }
            }.f,
            else => @compileError("translation() is only defined for 3x3 and 4x4 matrices"),
        };

        /// Diagonal scaling matrix.
        ///
        /// - 2×2: pure 2D scale; takes a `Vec2`.
        /// - 3×3: 2D scale embedded in a homogeneous matrix; takes a `Vec2`.
        /// - 4×4: 3D scale embedded in a homogeneous matrix; takes a `Vec3`.
        ///
        /// Only available for float matrices.
        pub const scaling = if (!is_float)
            @compileError("scaling() requires a float scalar type")
        else switch (n) {
            2 => struct {
                fn f(v: VecType(2, Scalar)) Self {
                    return fromColumnVectors(.{
                        .{ v.v[0], 0 },
                        .{ 0, v.v[1] },
                    });
                }
            }.f,
            3 => struct {
                fn f(v: VecType(2, Scalar)) Self {
                    return fromColumnVectors(.{
                        .{ v.v[0], 0, 0 },
                        .{ 0, v.v[1], 0 },
                        .{ 0, 0, 1 },
                    });
                }
            }.f,
            4 => struct {
                fn f(v: VecType(3, Scalar)) Self {
                    return fromColumnVectors(.{
                        .{ v.v[0], 0, 0, 0 },
                        .{ 0, v.v[1], 0, 0 },
                        .{ 0, 0, v.v[2], 0 },
                        .{ 0, 0, 0, 1 },
                    });
                }
            }.f,
            else => @compileError("scaling() is only defined for 2x2, 3x3, and 4x4 matrices"),
        };

        /// Constructs a right-handed view matrix.
        ///
        /// Maps `eye` to the origin and the viewing direction to -Z. The
        /// projection of `up` onto the plane perpendicular to the viewing
        /// direction determines +Y.
        ///
        /// Returns `null` when the squared length of `target - eye` or of the
        /// cross product of the unit viewing direction and `up` falls below
        /// `math.floatEps(Scalar)`.
        /// Only available for 4×4 float matrices.
        pub const lookAt = if (n == 4 and is_float) struct {
            fn f(eye: VecType(3, Scalar), target: VecType(3, Scalar), up: VecType(3, Scalar)) ?Self {
                const cam_fwd_unnorm = target.sub(eye);
                const fwd_len_sq = cam_fwd_unnorm.dot(cam_fwd_unnorm);
                if (fwd_len_sq < math.floatEps(Scalar)) return null;
                const cam_fwd = cam_fwd_unnorm.scale(1.0 / @sqrt(fwd_len_sq));

                const cam_right_unnorm = cam_fwd.cross(up);
                const right_len_sq = cam_right_unnorm.dot(cam_right_unnorm);
                if (right_len_sq < math.floatEps(Scalar)) return null;
                const cam_right = cam_right_unnorm.scale(1.0 / @sqrt(right_len_sq));

                const cam_up = cam_right.cross(cam_fwd);

                // View matrix = transpose(rotation) * translate(-eye)
                // Combining into one matrix (column-major):
                return fromColumnVectors(.{
                    .{ cam_right.v[0], cam_up.v[0], -cam_fwd.v[0], 0 },
                    .{ cam_right.v[1], cam_up.v[1], -cam_fwd.v[1], 0 },
                    .{ cam_right.v[2], cam_up.v[2], -cam_fwd.v[2], 0 },
                    .{
                        -cam_right.dot(eye),
                        -cam_up.dot(eye),
                        cam_fwd.dot(eye),
                        1,
                    },
                });
            }
        }.f else @compileError("lookAt() is only defined for 4x4 float matrices");

        /// Perspective projection mapping depth to [0, 1] (Vulkan / Metal / SDL3 GPU convention).
        ///
        /// `fov_y` is the full vertical field-of-view in radians. `aspect` is
        /// width / height. `near` and `far` are positive distances along the
        /// camera -Z axis; the near plane maps to depth 0, the far plane to 1.
        /// Only available for 4×4 float matrices.
        pub const perspective = if (n == 4 and is_float) struct {
            fn f(fov_y: Scalar, aspect: Scalar, near: Scalar, far: Scalar) Self {
                const half_tan = @tan(fov_y * @as(Scalar, 0.5));
                const inv_range = 1.0 / (near - far);
                return fromColumnVectors(.{
                    .{ 1.0 / (aspect * half_tan), 0, 0, 0 },
                    .{ 0, 1.0 / half_tan, 0, 0 },
                    .{ 0, 0, far * inv_range, -1 },
                    .{ 0, 0, near * far * inv_range, 0 },
                });
            }
        }.f else @compileError("perspective() is only defined for 4x4 float matrices");

        /// Orthographic projection mapping depth to [0, 1] (Vulkan / Metal / SDL3 GPU convention).
        ///
        /// `left`, `right_`, `bottom`, `top` define the view volume extents in
        /// view space. `near` and `far` are positive distances along the camera
        /// -Z axis; the near plane maps to depth 0, the far plane to 1.
        /// Only available for 4×4 float matrices.
        pub const ortho = if (n == 4 and is_float) struct {
            fn f(left: Scalar, right_: Scalar, bottom: Scalar, top: Scalar, near: Scalar, far: Scalar) Self {
                const rl = right_ - left;
                const tb = top - bottom;
                const fn_ = far - near;
                return fromColumnVectors(.{
                    .{ 2.0 / rl, 0, 0, 0 },
                    .{ 0, 2.0 / tb, 0, 0 },
                    .{ 0, 0, -1.0 / fn_, 0 },
                    .{ -(right_ + left) / rl, -(top + bottom) / tb, -near / fn_, 1 },
                });
            }
        }.f else @compileError("ortho() is only defined for 4x4 float matrices");

        /// Extracts the upper-left 3×3 submatrix from a 4×4 matrix.
        ///
        /// Drops translation from an affine matrix. To transform surface normals
        /// with nonuniform scale or shear, use the inverse transpose of this submatrix.
        /// Only available for 3×3 float matrices. The input uses the same storage order.
        pub const fromMat4 = if (n == 3 and is_float) struct {
            fn f(m4: MatTypeWithOptions(4, Scalar, options)) Self {
                const source = m4.toArray(.col_major);
                return fromColumnVectors(.{
                    .{ source[0][0], source[0][1], source[0][2] },
                    .{ source[1][0], source[1][1], source[1][2] },
                    .{ source[2][0], source[2][1], source[2][2] },
                });
            }
        }.f else @compileError("fromMat4() is only defined for 3x3 float matrices");
    };
}

const Vec2 = VecType(2, f32);
const Vec3 = VecType(3, f32);
const Vec4 = VecType(4, f32);
const Mat2 = MatType(2, f32);
const Mat3 = MatType(3, f32);
const Mat4 = MatType(4, f32);
const Rot3 = @import("rotor.zig").Rot3Type(f32);
const eps_normal: f32 = @sqrt(math.floatEps(f32));

test "Mat: identity" {
    const I = Mat3.identity;
    const v = Vec3.init(2, 3, 4);
    try std.testing.expect(I.mulVec(v).approxEql(v, 0));
    try std.testing.expect(I.mul(I).approxEql(I, 0));
}

test "Mat: fromCols, col, row" {
    const c0 = Vec2.init(1, 2);
    const c1 = Vec2.init(3, 4);
    const m = Mat2.fromCols(.{ c0, c1 });

    try std.testing.expect(m.col(0).approxEql(c0, 0));
    try std.testing.expect(m.col(1).approxEql(c1, 0));
    try std.testing.expect(m.row(0).approxEql(Vec2.init(1, 3), 0));
    try std.testing.expect(m.row(1).approxEql(Vec2.init(2, 4), 0));
}

test "Mat: arithmetic" {
    const a = Mat2.fromCols(.{
        Vec2.init(1, 2),
        Vec2.init(3, 4),
    });
    const b = Mat2.fromCols(.{
        Vec2.init(5, 6),
        Vec2.init(7, 8),
    });

    const sum = a.add(b);
    try std.testing.expect(sum.col(0).approxEql(Vec2.init(6, 8), 0));
    try std.testing.expect(sum.col(1).approxEql(Vec2.init(10, 12), 0));

    const diff = a.sub(b);
    try std.testing.expect(diff.col(0).approxEql(Vec2.init(-4, -4), 0));
    try std.testing.expect(diff.col(1).approxEql(Vec2.init(-4, -4), 0));

    const scaled = a.scale(2);
    try std.testing.expect(scaled.col(0).approxEql(Vec2.init(2, 4), 0));

    try std.testing.expect(a.neg().add(a).approxEql(Mat2.zero, 0));
}

test "Mat2: multiply" {
    // Column-major: m[col][row]
    // A = [[1,3],[2,4]] (row-major reading: row0=[1,3], row1=[2,4])
    const a = Mat2.fromCols(.{
        Vec2.init(1, 2),
        Vec2.init(3, 4),
    });
    // B = [[5,7],[6,8]]
    const b = Mat2.fromCols(.{
        Vec2.init(5, 6),
        Vec2.init(7, 8),
    });
    // AB: col0 = A * b_col0 = [1*5+3*6, 2*5+4*6] = [23, 34]
    //     col1 = A * b_col1 = [1*7+3*8, 2*7+4*8] = [31, 46]
    const ab = a.mul(b);
    try std.testing.expect(ab.col(0).approxEql(Vec2.init(23, 34), 0));
    try std.testing.expect(ab.col(1).approxEql(Vec2.init(31, 46), 0));
}

test "Mat: mulVec" {
    const m = Mat3.fromCols(.{
        Vec3.init(1, 0, 0),
        Vec3.init(0, 1, 0),
        Vec3.init(0, 0, 1),
    });
    const v = Vec3.init(2, 3, 4);
    try std.testing.expect(m.mulVec(v).approxEql(v, 0));

    // Scale x by 2
    const s = Mat3.fromCols(.{
        Vec3.init(2, 0, 0),
        Vec3.init(0, 1, 0),
        Vec3.init(0, 0, 1),
    });
    try std.testing.expect(s.mulVec(v).approxEql(Vec3.init(4, 3, 4), 0));
}

test "Mat: transpose" {
    const m = Mat2.fromCols(.{
        Vec2.init(1, 2),
        Vec2.init(3, 4),
    });
    const mt = m.transpose();
    try std.testing.expect(mt.col(0).approxEql(Vec2.init(1, 3), 0));
    try std.testing.expect(mt.col(1).approxEql(Vec2.init(2, 4), 0));

    // Double transpose = original
    try std.testing.expect(mt.transpose().approxEql(m, 0));
}

test "Mat: transpose of identity is identity" {
    try std.testing.expect(Mat3.identity.transpose().approxEql(Mat3.identity, 0));
    try std.testing.expect(Mat4.identity.transpose().approxEql(Mat4.identity, 0));
}

test "Mat: trace" {
    const m = Mat3.fromCols(.{
        Vec3.init(2, 0, 0),
        Vec3.init(0, 3, 0),
        Vec3.init(0, 0, 5),
    });
    try std.testing.expectEqual(@as(f32, 10), m.trace());
    try std.testing.expectEqual(@as(f32, 3), Mat3.identity.trace());
}

test "Mat2: det" {
    const m = Mat2.fromCols(.{
        Vec2.init(1, 3),
        Vec2.init(2, 4),
    });
    // det = 1*4 - 2*3 = -2
    try std.testing.expectEqual(@as(f32, -2), m.det());
    try std.testing.expectEqual(@as(f32, 1), Mat2.identity.det());
}

test "Mat3: det" {
    const m = Mat3.fromCols(.{
        Vec3.init(1, 4, 7),
        Vec3.init(2, 5, 8),
        Vec3.init(3, 6, 10),
    });

    // This is a well-known matrix with det = -3
    const eps: f32 = 1e-5;
    try std.testing.expect(@abs(m.det() - (-3.0)) < eps);
    try std.testing.expectEqual(@as(f32, 1), Mat3.identity.det());
}

test "Mat4: det" {
    try std.testing.expectEqual(@as(f32, 1), Mat4.identity.det());

    // Scaling matrix: det = product of diagonal
    const s = Mat4.scaling(Vec3.init(2, 3, 4));
    try std.testing.expectEqual(@as(f32, 24), s.det());

    // Rotation matrices have det = 1
    const pi = math.pi;
    const r = Mat4.rotation(pi / 3.0, Vec3.init(0, 1, 0));
    const eps: f32 = 1e-5;
    try std.testing.expect(@abs(r.det() - 1.0) < eps);
}

test "Mat2: inverse" {
    const m = Mat2.fromCols(.{
        Vec2.init(4, 3),
        Vec2.init(2, 1),
    });
    const inv = m.inverse();
    // M * M^-1 = I
    if (!m.mul(inv).approxEql(Mat2.identity, eps_normal)) return error.TestUnexpectedResult;
    if (!inv.mul(m).approxEql(Mat2.identity, eps_normal)) return error.TestUnexpectedResult;
}

test "Mat3: inverse" {
    const m = Mat3.fromCols(.{
        Vec3.init(1, 4, 7),
        Vec3.init(2, 5, 8),
        Vec3.init(3, 6, 10),
    });
    const inv = m.inverse();
    if (!m.mul(inv).approxEql(Mat3.identity, eps_normal)) return error.TestUnexpectedResult;
    if (!inv.mul(m).approxEql(Mat3.identity, eps_normal)) return error.TestUnexpectedResult;
}

test "Mat4: inverse" {
    // Translation inverse
    const t = Mat4.translation(Vec3.init(3, 4, 5));
    const t_inv = t.inverse();
    if (!t.mul(t_inv).approxEql(Mat4.identity, eps_normal)) return error.TestUnexpectedResult;

    // Rotation inverse
    const pi = math.pi;
    const r = Mat4.rotation(pi / 3.0, Vec3.init(1, 1, 1).normalize());
    const r_inv = r.inverse();
    if (!r.mul(r_inv).approxEql(Mat4.identity, eps_normal)) return error.TestUnexpectedResult;

    // Combined transform
    const m = t.mul(r).mul(Mat4.scaling(Vec3.init(2, 3, 4)));
    const m_inv = m.inverse();
    if (!m.mul(m_inv).approxEql(Mat4.identity, eps_normal)) return error.TestUnexpectedResult;
    if (!m_inv.mul(m).approxEql(Mat4.identity, eps_normal)) return error.TestUnexpectedResult;
}

test "Mat4: identity mulVec" {
    const v = Vec4.init(1, 2, 3, 4);
    try std.testing.expect(Mat4.identity.mulVec(v).approxEql(v, 0));
}

test "Mat: mul associativity" {
    const a = Mat2.fromCols(.{
        Vec2.init(1, 2),
        Vec2.init(3, 4),
    });
    const b = Mat2.fromCols(.{
        Vec2.init(5, 6),
        Vec2.init(7, 8),
    });
    const c = Mat2.fromCols(.{
        Vec2.init(9, 10),
        Vec2.init(11, 12),
    });

    // (A*B)*C == A*(B*C)
    try std.testing.expect(a.mul(b).mul(c).approxEql(a.mul(b.mul(c)), 0));
}

test "Mat3: translation (2D homogeneous)" {
    const t = Mat3.translation(Vec2.init(5, 7));

    // Identity with last column set to (5, 7, 1)
    try std.testing.expect(t.col(0).approxEql(Vec3.init(1, 0, 0), 0));
    try std.testing.expect(t.col(1).approxEql(Vec3.init(0, 1, 0), 0));
    try std.testing.expect(t.col(2).approxEql(Vec3.init(5, 7, 1), 0));

    // Translating a 2D point (w=1)
    const p = Vec3.init(1, 2, 1);
    try std.testing.expect(t.mulVec(p).approxEql(Vec3.init(6, 9, 1), 0));

    // Direction (w=0) unaffected
    const d = Vec3.init(1, 0, 0);
    try std.testing.expect(t.mulVec(d).approxEql(d, 0));
}

test "Mat4: translation" {
    const t = Mat4.translation(Vec3.init(3, 4, 5));

    // Should be identity with column 3 set to (3, 4, 5, 1)
    try std.testing.expect(t.col(0).approxEql(Vec4.init(1, 0, 0, 0), 0));
    try std.testing.expect(t.col(1).approxEql(Vec4.init(0, 1, 0, 0), 0));
    try std.testing.expect(t.col(2).approxEql(Vec4.init(0, 0, 1, 0), 0));
    try std.testing.expect(t.col(3).approxEql(Vec4.init(3, 4, 5, 1), 0));

    // Translating a point (w=1)
    const p = Vec4.init(1, 2, 3, 1);
    const tp = t.mulVec(p);
    try std.testing.expect(tp.approxEql(Vec4.init(4, 6, 8, 1), 0));

    // Translating a direction (w=0) should not change it
    const d = Vec4.init(1, 0, 0, 0);
    try std.testing.expect(t.mulVec(d).approxEql(d, 0));
}

test "Mat2: scaling" {
    const s = Mat2.scaling(Vec2.init(3, 5));
    try std.testing.expect(s.col(0).approxEql(Vec2.init(3, 0), 0));
    try std.testing.expect(s.col(1).approxEql(Vec2.init(0, 5), 0));

    const v = Vec2.init(2, 4);
    try std.testing.expect(s.mulVec(v).approxEql(Vec2.init(6, 20), 0));
}

test "Mat3: scaling (2D homogeneous)" {
    const s = Mat3.scaling(Vec2.init(2, 3));
    try std.testing.expect(s.col(0).approxEql(Vec3.init(2, 0, 0), 0));
    try std.testing.expect(s.col(1).approxEql(Vec3.init(0, 3, 0), 0));
    try std.testing.expect(s.col(2).approxEql(Vec3.init(0, 0, 1), 0));

    // Scale a 2D point (w=1)
    const p = Vec3.init(4, 5, 1);
    try std.testing.expect(s.mulVec(p).approxEql(Vec3.init(8, 15, 1), 0));
}

test "Mat4: scaling" {
    const s = Mat4.scaling(Vec3.init(2, 3, 4));

    // Diagonal should be (2, 3, 4, 1)
    try std.testing.expect(s.col(0).approxEql(Vec4.init(2, 0, 0, 0), 0));
    try std.testing.expect(s.col(1).approxEql(Vec4.init(0, 3, 0, 0), 0));
    try std.testing.expect(s.col(2).approxEql(Vec4.init(0, 0, 4, 0), 0));
    try std.testing.expect(s.col(3).approxEql(Vec4.init(0, 0, 0, 1), 0));

    const v = Vec4.init(1, 1, 1, 1);
    try std.testing.expect(s.mulVec(v).approxEql(Vec4.init(2, 3, 4, 1), 0));
}

test "Mat4: lookAt" {
    const eps = @sqrt(math.floatEps(f32));

    // Camera at (0,0,5), looking at origin, Y up
    const eye = Vec3.init(0, 0, 5);
    const target = Vec3.init(0, 0, 0);
    const up = Vec3.init(0, 1, 0);
    const view = Mat4.lookAt(eye, target, up) orelse return error.TestUnexpectedResult;

    // Eye should map to origin
    const eye_h = Vec4.init(0, 0, 5, 1);
    const result = view.mulVec(eye_h);
    try std.testing.expect(@abs(result.v[0]) < eps);
    try std.testing.expect(@abs(result.v[1]) < eps);
    try std.testing.expect(@abs(result.v[2]) < eps);

    // Target should be along -Z in view space (z < 0)
    const target_h = Vec4.init(0, 0, 0, 1);
    const target_view = view.mulVec(target_h);
    try std.testing.expect(target_view.v[2] < 0);

    // Up direction should map to +Y
    const up_dir = Vec4.init(0, 1, 0, 0);
    const up_view = view.mulVec(up_dir);
    try std.testing.expect(@abs(up_view.v[1] - 1.0) < eps);
}

test "Mat4: lookAt degenerate" {
    const eye = Vec3.init(0, 0, 5);
    const target = Vec3.init(0, 0, 0);

    // Up parallel to forward → null
    const up_parallel = Vec3.init(0, 0, -1); // same as fwd direction
    try std.testing.expect(Mat4.lookAt(eye, target, up_parallel) == null);

    // Eye == target → null
    try std.testing.expect(Mat4.lookAt(eye, eye, Vec3.init(0, 1, 0)) == null);
}

test "Mat4: perspective" {
    const pi = math.pi;
    const p = Mat4.perspective(pi / 2.0, 1.0, 0.1, 100.0);
    const eps: f32 = 1e-5;

    // Near plane point (0,0,-near,1) should map to z=0 after perspective divide
    const near_pt = p.mulVec(Vec4.init(0, 0, -0.1, 1));
    const near_ndc_z = near_pt.v[2] / near_pt.v[3];
    try std.testing.expect(@abs(near_ndc_z) < eps);

    // Far plane point (0,0,-far,1) should map to z=1 after perspective divide
    const far_pt = p.mulVec(Vec4.init(0, 0, -100.0, 1));
    const far_ndc_z = far_pt.v[2] / far_pt.v[3];
    try std.testing.expect(@abs(far_ndc_z - 1.0) < eps);

    // Center point should map to (0,0) in xy
    const center = p.mulVec(Vec4.init(0, 0, -1.0, 1));
    try std.testing.expect(@abs(center.v[0]) < eps);
    try std.testing.expect(@abs(center.v[1]) < eps);
}

test "Mat4: ortho" {
    const o = Mat4.ortho(-1, 1, -1, 1, 0, 1);
    const eps: f32 = 1e-5;

    // Depth midpoint z=-0.5 (halfway between -near=0 and -far=-1) maps to 0.5
    const center = o.mulVec(Vec4.init(0, 0, -0.5, 1));
    try std.testing.expect(@abs(center.v[0]) < eps);
    try std.testing.expect(@abs(center.v[1]) < eps);
    try std.testing.expect(@abs(center.v[2] - 0.5) < eps);

    // Near plane z=-near=0 maps to 0
    const near_pt = o.mulVec(Vec4.init(0, 0, 0, 1));
    try std.testing.expect(@abs(near_pt.v[2]) < eps);

    // Far plane z=-far=-1 maps to 1
    const far_pt = o.mulVec(Vec4.init(0, 0, -1, 1));
    try std.testing.expect(@abs(far_pt.v[2] - 1.0) < eps);

    // Corners should map to ±1 in xy
    const corner = o.mulVec(Vec4.init(1, 1, 0, 1));
    try std.testing.expect(@abs(corner.v[0] - 1.0) < eps);
    try std.testing.expect(@abs(corner.v[1] - 1.0) < eps);

    const corner_neg = o.mulVec(Vec4.init(-1, -1, 0, 1));
    try std.testing.expect(@abs(corner_neg.v[0] - (-1.0)) < eps);
    try std.testing.expect(@abs(corner_neg.v[1] - (-1.0)) < eps);
}

test "Mat2: rotation" {
    const pi = math.pi;
    const eps = @sqrt(math.floatEps(f32));

    // 90° CCW: (1,0) → (0,1)
    const r = Mat2.rotation(pi / 2.0);
    const v = Vec2.init(1, 0);
    const rv = r.mulVec(v);
    try std.testing.expect(@abs(rv.v[0]) < eps);
    try std.testing.expect(@abs(rv.v[1] - 1.0) < eps);

    // 0° should be identity
    try std.testing.expect(Mat2.rotation(0).approxEql(Mat2.identity, 0));
}

test "Mat3: rotation (2D homogeneous)" {
    const pi = math.pi;
    const eps = @sqrt(math.floatEps(f32));

    // 90° CCW: (1,0,1) → (0,1,1)
    const r = Mat3.rotation(pi / 2.0);
    const v = Vec3.init(1, 0, 1);
    const rv = r.mulVec(v);
    try std.testing.expect(@abs(rv.v[0]) < eps);
    try std.testing.expect(@abs(rv.v[1] - 1.0) < eps);
    try std.testing.expect(@abs(rv.v[2] - 1.0) < eps);
}

test "Mat4: rotation (axis-angle)" {
    const pi = math.pi;
    const eps = @sqrt(math.floatEps(f32));
    const e1 = Vec3.init(1, 0, 0);
    const e2 = Vec3.init(0, 1, 0);
    const e3 = Vec3.init(0, 0, 1);

    // 90° around Z: (1,0,0) → (0,1,0)
    const rz = Mat4.rotation(pi / 2.0, e3);
    const v = Vec4.init(1, 0, 0, 1);
    const rzv = rz.mulVec(v);
    try std.testing.expect(@abs(rzv.v[0]) < eps);
    try std.testing.expect(@abs(rzv.v[1] - 1.0) < eps);
    try std.testing.expect(@abs(rzv.v[2]) < eps);
    try std.testing.expect(@abs(rzv.v[3] - 1.0) < eps);

    // 90° around Y: (1,0,0) → (0,0,-1)
    const ry = Mat4.rotation(pi / 2.0, e2);
    const ryv = ry.mulVec(v);
    try std.testing.expect(@abs(ryv.v[0]) < eps);
    try std.testing.expect(@abs(ryv.v[2] - (-1.0)) < eps);

    // 90° around X: (0,1,0) → (0,0,1)
    const rx = Mat4.rotation(pi / 2.0, e1);
    const vy = Vec4.init(0, 1, 0, 1);
    const rxv = rx.mulVec(vy);
    try std.testing.expect(@abs(rxv.v[1]) < eps);
    try std.testing.expect(@abs(rxv.v[2] - 1.0) < eps);

    // Identity rotation (0 angle)
    try std.testing.expect(Mat4.rotation(0, e3).approxEql(Mat4.identity, 0));
}

test "Mat3: fromMat4" {
    // Extract upper-left 3x3 from a Mat4
    const m4 = Mat4.fromCols(.{
        Vec4.init(1, 2, 3, 0),
        Vec4.init(5, 6, 7, 0),
        Vec4.init(9, 10, 11, 0),
        Vec4.init(13, 14, 15, 1),
    });
    const m3 = Mat3.fromMat4(m4);
    try std.testing.expect(m3.col(0).approxEql(Vec3.init(1, 2, 3), 0));
    try std.testing.expect(m3.col(1).approxEql(Vec3.init(5, 6, 7), 0));
    try std.testing.expect(m3.col(2).approxEql(Vec3.init(9, 10, 11), 0));

    // Roundtrip: rotation Mat4 → Mat3 should match Rotor3.toMat3
    const pi = math.pi;
    const axis = Vec3.init(0, 1, 0);
    const rot4 = Mat4.rotation(pi / 3.0, axis);
    const rot3 = Mat3.fromMat4(rot4);
    const rotor = Rot3.fromAxisAngle(pi / 3.0, axis);
    if (!rot3.approxEql(rotor.toMat3(), eps_normal)) return error.TestUnexpectedResult;
}

test "checked inverse rejects singular matrices" {
    try std.testing.expectEqual(null, Mat2.zero.inverseChecked());
    try std.testing.expect(Mat2.identity.inverseChecked().?.eql(Mat2.identity));
}

test "order changes physical storage without changing element access" {
    const RowMat = MatTypeWithOptions(3, f32, .{ .storage_order = .row_major });
    const rows: [3][3]f32 = .{ .{ 1, 2, 3 }, .{ 4, 5, 6 }, .{ 7, 8, 9 } };
    const columns: [3][3]f32 = .{ .{ 1, 4, 7 }, .{ 2, 5, 8 }, .{ 3, 6, 9 } };
    const col_major = Mat3.fromRows(rows);
    var row_major = RowMat.fromArray(columns, .col_major);

    try std.testing.expectEqual(rows[0], @as([3]f32, row_major.m[0]));
    try std.testing.expectEqual(columns[0], @as([3]f32, col_major.m[0]));
    try std.testing.expectEqual(rows, row_major.toArray(.row_major));
    try std.testing.expectEqual(columns, row_major.toArray(.col_major));
    try std.testing.expectEqual(RowMat, @TypeOf(col_major.toStorageOrder(.row_major)));
    try std.testing.expect(col_major.toStorageOrder(.row_major).eql(row_major));
    try std.testing.expect(row_major.toStorageOrder(.col_major).eql(col_major));

    var indices = [2]usize{ 1, 2 };
    std.mem.doNotOptimizeAway(&indices);
    const r, const c = indices;
    try std.testing.expectEqual(6, row_major.get(r, c));
    try std.testing.expectEqual(col_major.col(c), row_major.col(c));
    try std.testing.expectEqual(col_major.row(r), row_major.row(r));
    row_major.set(r, c, -6);
    try std.testing.expectEqual(-6, row_major.get(r, c));
    try std.testing.expectEqual(8, row_major.get(c, r));
}

test "matrix algebra agrees across storage orders" {
    inline for (2..5) |n| {
        const ColMat = MatType(n, f32);
        const RowMat = MatTypeWithOptions(n, f32, .{ .storage_order = .row_major });
        var a: ColMat = .identity;
        a.set(0, n - 1, 3);
        a.set(n - 1, n - 1, 2);
        var b: ColMat = .identity;
        b.set(n - 1, 0, 2);
        const ra = a.toStorageOrder(.row_major);
        const rb = b.toStorageOrder(.row_major);
        const v = VecType(n, f32).splat(2);

        try std.testing.expect(ra.mul(rb).toStorageOrder(.col_major).eql(a.mul(b)));
        try std.testing.expect(ra.mulVec(v).eql(a.mulVec(v)));
        try std.testing.expect(ra.transpose().toStorageOrder(.col_major).eql(a.transpose()));
        try std.testing.expectEqual(a.det(), ra.det());
        try std.testing.expect(ra.mul(ra.inverseChecked().?).approxEql(RowMat.identity, 1e-6));
        try std.testing.expectEqual(null, RowMat.zero.inverseChecked());
    }
}

test "homogeneous helpers distinguish 2D and 3D points and directions" {
    inline for (.{ StorageOrder.col_major, .row_major }) |order| {
        const M3 = MatTypeWithOptions(3, f32, .{ .storage_order = order });
        const M4 = MatTypeWithOptions(4, f32, .{ .storage_order = order });
        const affine2 = M3.translation(Vec2.init(4, 5)).mul(M3.scaling(Vec2.init(2, 3)));
        const affine3 = M4.translation(Vec3.init(4, 5, 6)).mul(M4.scaling(Vec3.init(2, 3, 4)));
        try std.testing.expect(affine2.transformPoint(.one).eql(Vec2.init(6, 8)));
        try std.testing.expect(affine2.transformDirection(.one).eql(Vec2.init(2, 3)));
        try std.testing.expect(affine3.transformPoint(.one).eql(Vec3.init(6, 8, 10)));
        try std.testing.expect(affine3.transformDirection(.one).eql(Vec3.init(2, 3, 4)));
        try std.testing.expect(M3.fromMat4(affine3).eql(M3.fromRows(.{
            .{ 2, 0, 0 }, .{ 0, 3, 0 }, .{ 0, 0, 4 },
        })));
    }
}

test "checked projection rejects zero and non-finite homogeneous coordinates" {
    inline for (.{ StorageOrder.col_major, .row_major }) |order| {
        const M3 = MatTypeWithOptions(3, f32, .{ .storage_order = order });
        const M4 = MatTypeWithOptions(4, f32, .{ .storage_order = order });
        const projection = M4.perspective(math.pi / 2.0, 1, 0.25, 8);
        try std.testing.expectApproxEqAbs(@as(f32, 0), projection.projectPoint(Vec3.init(0, 0, -0.25)).?.v[2], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 1), projection.projectPoint(Vec3.init(0, 0, -8)).?.v[2], 1e-6);
        try std.testing.expectEqual(null, projection.projectPoint(.zero));

        var planar = M3.identity;
        planar.set(2, 2, 2);
        try std.testing.expect(planar.projectPoint(Vec2.init(2, 4)).?.eql(Vec2.init(1, 2)));
        planar.set(2, 2, math.inf(f32));
        try std.testing.expectEqual(null, planar.projectPoint(.one));
        planar.set(2, 2, 1);
        planar.set(0, 0, math.inf(f32));
        try std.testing.expectEqual(null, planar.projectPoint(.one));
    }
}
