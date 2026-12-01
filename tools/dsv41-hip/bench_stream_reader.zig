//! Times DeepSeek's visible reply reader on cumulative eight-byte chunks; prints elapsed nanoseconds and a checksum.
const std = @import("std");
const reply = @import("reply");

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 4) return error.ExpectedChunksRepeatsMode;
    const chunks = try std.fmt.parseInt(usize, args[1], 10);
    const repeats = try std.fmt.parseInt(usize, args[2], 10);
    if (chunks < 32 or repeats == 0) return error.ExpectedAtLeast32ChunksAndOneRepeat;
    const thinking = std.mem.eql(u8, args[3], "mixed");
    if (!thinking and !std.mem.eql(u8, args[3], "content")) return error.UnknownMode;
    const width = 8;
    const text = try init.arena.allocator().alloc(u8, try std.math.mul(usize, width, chunks));
    const sample = "review file\ninspect code paths, then check the reply.\n\n<near a tag> ";
    for (text, 0..) |*b, i| b.* = sample[i % sample.len];
    if (thinking) {
        const transition = text.len / 2 + 3;
        const tool = text.len - text.len / 8 + 5;
        @memcpy(text[transition..][0..reply.think_end.len], reply.think_end);
        @memcpy(text[tool..][0..reply.calls_start.len], reply.calls_start);
    }
    const start = std.Io.Clock.awake.now(init.io).toNanoseconds();
    var signature: u64 = 0;
    for (0..repeats) |_| {
        var state: if (@hasDecl(reply, "Stream")) reply.Stream else void = if (@hasDecl(reply, "Stream")) .{} else {};
        for (1..chunks + 1) |i| {
            const prefix = text[0 .. i * width];
            const view = if (@hasDecl(reply, "Stream")) state.shown(prefix, thinking) else reply.shown(prefix, thinking);
            signature = signature *% 31 +% view.reasoning.len *% 13 +% view.content.len;
            std.mem.doNotOptimizeAway(signature);
        }
    }
    const elapsed = std.Io.Clock.awake.now(init.io).toNanoseconds() - start;
    std.debug.print("{d} {d}\n", .{ elapsed, signature });
}
