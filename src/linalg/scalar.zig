pub fn requireNumeric(comptime Scalar: type) void {
    switch (@typeInfo(Scalar)) {
        .int, .float => {},
        else => @compileError("vectors and matrices require an integer or float scalar"),
    }
}

pub fn requireFloat(comptime Scalar: type) void {
    if (@typeInfo(Scalar) != .float) @compileError("this type requires a float scalar");
}
