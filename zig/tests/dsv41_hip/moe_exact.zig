//! Compare the general and specialized expert kernels on identical synthetic TP2 inputs, byte for byte.
const std = @import("std");
const gpu = @import("gpu");
const dsv41 = @import("dsv41");
const xe = dsv41.exl3_experts;
const widths = [_]usize{ 1, 4, 6, 8, 9, 12, 16 };
const k2_pairs = [_][2]u32{ .{ 4, 8 }, .{ 6, 8 }, .{ 6, 10 } };
const D = 5120;
const I = 1152;
const E = 385;
const S = 7;
const R = 16;

const Owner = struct {
    a: std.mem.Allocator,
    d: *const gpu.Driver,
    buffers: std.ArrayList(gpu.DeviceBuffer) = .empty,

    fn alloc(p: *Owner, n: usize) !gpu.DeviceBuffer {
        var buffer = try gpu.DeviceBuffer.alloc(p.d, n);
        errdefer buffer.free();
        try p.buffers.append(p.a, buffer);
        return buffer;
    }

    fn upload(p: *Owner, data: []const u8) !u64 {
        const buffer = try p.alloc(data.len);
        try buffer.upload(0, data);
        return buffer.ptr;
    }

    fn deinit(p: *Owner) void {
        for (p.buffers.items) |*buffer| buffer.free();
        p.buffers.deinit(p.a);
    }
};

fn experts(p: *Owner, gu: [2]u32, dn: [2]u32, masks: [2]u32) !dsv41.weights.Experts {
    var kinds_ptr: [3]u64 = undefined;
    var address: [3]u64 = undefined;
    var rng = std.Random.DefaultPrng.init(14452);
    const random = rng.random();
    const tor = try p.a.alloc(u8, D * I * @max(gu[1], dn[1]) / 16);
    defer p.a.free(tor);
    for (&address, &kinds_ptr, 0..) |*addr, *kinds_addr, stage| {
        const pair = if (stage == 2) dn else gu;
        var trellis: [2]u64 = undefined;
        for (pair, &trellis) |k2, *ptr| {
            const data = tor[0 .. D * I * k2 / 16];
            random.bytes(data);
            ptr.* = try p.upload(data);
        }
        var kinds: [E]i32 = undefined;
        var pointers: [E]u64 = undefined;
        for (0..E) |e| {
            const side = e % 2;
            kinds[e] = @intCast(pair[side]);
            pointers[e] = trellis[side];
        }
        kinds[E - 1] = @intCast(pair[1]);
        pointers[E - 1] = trellis[1];
        addr.* = try p.upload(std.mem.asBytes(&pointers));
        kinds_addr.* = try p.upload(std.mem.asBytes(&kinds));
    }
    const scales = try p.a.alloc(u16, E * D);
    defer p.a.free(scales);
    for (scales, 0..) |*val, v| val.* = if (v % 7 == 0) 0xbc00 else 0x3c00;
    const wide = try p.upload(std.mem.sliceAsBytes(scales));
    const narrow = try p.upload(std.mem.sliceAsBytes(scales[0 .. E * I]));
    return .{
        .trellis = 0,
        .gate_ptr = address[0],
        .up_ptr = address[1],
        .down_ptr = address[2],
        .gate_k2 = kinds_ptr[0],
        .up_k2 = kinds_ptr[1],
        .down_k2 = kinds_ptr[2],
        .suh_g = wide,
        .suh_u = wide,
        .svh_g = narrow,
        .svh_u = narrow,
        .suh_d = narrow,
        .svh_d = wide,
        .count = E,
        .dims = D,
        .width = I,
        .down_k = I,
        .down_n = D,
        .k2_gu = gu,
        .k2_d = dn,
        .k2_masks = masks,
    };
}

const Scratch = struct {
    buffer: gpu.DeviceBuffer,
    args: xe.DecodeScratch,
    offsets: [13]usize,
    sizes: [13]usize,

    fn init(p: *Owner) !Scratch {
        const sizes = try xe.DecodeScratch.sizes(R, S, D, I, E);
        var offsets: [13]usize = undefined;
        var bytes: usize = 0;
        for (sizes, &offsets) |len, *off| {
            off.* = std.mem.alignForward(usize, bytes, 128);
            bytes = off.* + len;
        }
        const buffer = try p.alloc(bytes);
        try buffer.fill8(0, null);
        var addr: [13]u64 = undefined;
        for (offsets, &addr) |off, *ptr| ptr.* = buffer.ptr + off;
        return .{ .buffer = buffer, .offsets = offsets, .sizes = sizes, .args = .{
            .rows = R,
            .slots = S,
            .xg = addr[0],
            .xu = addr[1],
            .xd = addr[2],
            .z = addr[3],
            .y = addr[4],
            .cnt_gu = addr[5],
            .cnt_d = addr[6],
            .epoch = addr[7],
            .ready = addr[8],
            .ready_cnt = addr[9],
            .ids = addr[10],
            .count = addr[11],
            .members = addr[12],
        } };
    }

    fn checkCounters(sc: Scratch, expected_epoch: u32) !void {
        var words: [R * S * (D / 128)]u32 = undefined;
        for ([_]usize{ 5, 6, 9 }) |i| {
            const values = words[0 .. sc.sizes[i] / 4];
            try sc.buffer.download(sc.offsets[i], std.mem.sliceAsBytes(values));
            for (values) |v| if (v != 0) return error.ExpertCounterNotReset;
        }
        var epoch: u32 = undefined;
        try sc.buffer.download(sc.offsets[7], std.mem.asBytes(&epoch));
        if (epoch != expected_epoch) return error.BadExpertEpoch;
    }

    fn section(sc: Scratch, i: usize) gpu.DeviceBuffer {
        return .{ .d = sc.buffer.d, .ptr = sc.buffer.ptr + sc.offsets[i], .len = sc.sizes[i] };
    }

    fn checkUnused(sc: Scratch, pick: []const i32, middle: []const u8) !void {
        const row_bytes = I * @sizeOf(u16);
        var spot: [D * @sizeOf(f32)]u8 = undefined;
        for (0..R * S) |p| {
            if (p < pick.len and pick[p] >= 0 and pick[p] < E) continue;
            if (!std.mem.allEqual(u8, middle[p * row_bytes ..][0..row_bytes], 0xa7)) return error.ExpertInactiveMiddleWritten;
            try sc.section(4).download(p * spot.len, &spot);
            if (!std.mem.allEqual(u8, &spot, 0x35)) return error.ExpertInactiveSlotWritten;
        }
    }
};

fn routes(style: usize, pick: *[R * S]i32, wts: *[R * S]f32) void {
    for (0..R) |r| for (0..S) |slot| {
        const flat = r * S + slot;
        const solo = r * (S - 1) + slot;
        const keep = slot < style * 3;
        pick[flat] = @intCast(if (slot == S - 1) E - 1 else if (keep) slot else solo);
        if (style == 3 and (r == 0 or slot == 2)) pick[flat] = if (flat % 2 == 0) -1 else E;
        wts[flat] = if (slot == S - 1) 1 else @as(f32, @floatFromInt(slot + 1)) / 32.0;
    };
}

pub fn compare(a: std.mem.Allocator, d: *const gpu.Driver, s: gpu.Stream, kit: *const gpu.Kit) !usize {
    const kernels = try dsv41.hip_load.exl3Experts(kit);
    var cases: usize = 0;
    for ([_][2]usize{ .{ 0, 0 }, .{ 1, 1 }, .{ 2, 2 }, .{ 1, 2 } }) |stage| {
        var pool: Owner = .{ .a = a, .d = d };
        defer pool.deinit();
        const masks = [2]u32{ xe.tp2_masks[stage[0]], xe.tp2_masks[stage[1]] };
        const ex = try experts(&pool, k2_pairs[stage[0]], k2_pairs[stage[1]], masks);
        const before = try Scratch.init(&pool);
        const after = try Scratch.init(&pool);
        const x = try a.alloc(u16, R * D);
        defer a.free(x);
        const dev_x = try pool.alloc(x.len * @sizeOf(u16));
        const dev_pick = try pool.alloc(R * S * @sizeOf(i32));
        const dev_wts = try pool.alloc(R * S * @sizeOf(f32));
        const dev_y = try pool.alloc(R * D * @sizeOf(f32));
        const lhs = try a.alloc(u8, dev_y.len);
        defer a.free(lhs);
        const rhs = try a.alloc(u8, dev_y.len);
        defer a.free(rhs);
        var epoch: u32 = 0;
        for (widths) |rows| {
            if (xe.tp2Kernels(&kernels, ex, after.args, rows) == null) return error.SpecializationNotSelected;
            for (0..3) |style| {
                var captured: ?gpu.graph.Exec = null;
                defer if (captured) |*exec| exec.deinit();
                if (style == 2) {
                    try gpu.graph.beginCapture(s, .thread_local);
                    xe.decodeTp2(&kernels, s, ex, after.args, dev_x.ptr, D, dev_pick.ptr, dev_wts.ptr, dev_y.ptr, rows, 7) catch |err| {
                        if (gpu.graph.endCapture(s)) |capture| {
                            var graph = capture;
                            graph.deinit();
                        } else |_| {}
                        return err;
                    };
                    var graph = try gpu.graph.endCapture(s);
                    defer graph.deinit();
                    captured = try graph.instantiate();
                }
                const replays: usize = if (captured != null) 2 else 1;
                for (0..replays) |replay| {
                    var pick: [R * S]i32 = undefined;
                    var wts: [R * S]f32 = undefined;
                    const pattern = style + replay;
                    routes(pattern, &pick, &wts);
                    for (x, 0..) |*v, i| {
                        const val = @as(f32, @floatFromInt(@as(i32, @intCast((i + 11 * pattern) % 33)) - 16)) * 0x1p-12;
                        v.* = @truncate(@as(u32, @bitCast(val)) >> 16);
                    }
                    try dev_x.upload(0, std.mem.sliceAsBytes(x));
                    try dev_pick.upload(0, std.mem.asBytes(&pick));
                    try dev_wts.upload(0, std.mem.asBytes(&wts));
                    for ([_]Scratch{ before, after }) |sc| {
                        try sc.section(2).fill8(0xa7, null);
                        try sc.section(4).fill8(0x35, null);
                    }
                    const out_bytes = rows * D * @sizeOf(f32);
                    const mid_bytes = R * S * I * @sizeOf(u16);
                    try dev_y.fill8(0x5a, null);
                    try xe.decode(&kernels, s, ex, before.args, dev_x.ptr, D, dev_pick.ptr, dev_wts.ptr, dev_y.ptr, rows, 7);
                    try s.synchronize();
                    try dev_y.download(0, lhs);
                    try dev_y.fill8(0xa5, null);
                    if (captured) |exec| {
                        try exec.launchOn(s);
                    } else try xe.decodeTp2(&kernels, s, ex, after.args, dev_x.ptr, D, dev_pick.ptr, dev_wts.ptr, dev_y.ptr, rows, 7);
                    try s.synchronize();
                    try dev_y.download(0, rhs);
                    if (!std.mem.eql(u8, lhs[0..out_bytes], rhs[0..out_bytes])) {
                        std.debug.print("TP2 expert fp32 output mismatch: masks {any}, rows {d}, pattern {d}\n", .{ masks, rows, pattern });
                        return error.ExpertOutputMismatch;
                    }
                    if (!std.mem.allEqual(u8, lhs[out_bytes..], 0x5a) or !std.mem.allEqual(u8, rhs[out_bytes..], 0xa5)) {
                        return error.ExpertExtraOutputWritten;
                    }
                    try before.buffer.download(before.offsets[2], lhs[0..mid_bytes]);
                    try after.buffer.download(after.offsets[2], rhs[0..mid_bytes]);
                    if (!std.mem.eql(u8, lhs[0..mid_bytes], rhs[0..mid_bytes])) {
                        std.debug.print("TP2 expert fp16 middle mismatch: masks {any}, rows {d}, pattern {d}\n", .{ masks, rows, pattern });
                        return error.ExpertActivationMismatch;
                    }
                    try before.checkUnused(pick[0 .. rows * S], lhs[0..mid_bytes]);
                    try after.checkUnused(pick[0 .. rows * S], rhs[0..mid_bytes]);
                    epoch += 1;
                    try before.checkCounters(epoch);
                    try after.checkCounters(epoch);
                    cases += 1;
                }
            }
        }
    }
    return cases;
}
