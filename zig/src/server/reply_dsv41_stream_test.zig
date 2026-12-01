const std = @import("std");
const reply = @import("reply_dsv41.zig");

const think_end = "</think>";
const dsml = "\u{ff5c}DSML\u{ff5c}";
const calls_start = "\n\n<" ++ dsml ++ " calls";
const calls = calls_start ++ ">\n<" ++ dsml ++ " invoke name=\"lookup\">\n<" ++
    dsml ++ " parameter name=\"query\" string=\"true\">München 🍵</" ++
    dsml ++ " parameter>\n</" ++ dsml ++ " invoke>\n</" ++ dsml ++ " calls>";

fn visibleEnd(text: []const u8, from: usize, markers: []const []const u8) usize {
    for (from..text.len) |at| {
        const tail = text[at..];
        for (markers) |marker| {
            const len = @min(tail.len, marker.len);
            if (std.mem.eql(u8, tail[0..len], marker[0..len])) return at;
        }
    }
    return text.len;
}

fn reference(text: []const u8, thinking: bool) struct { reasoning: []const u8, content: []const u8 } {
    const reason_end = if (thinking) visibleEnd(text, 0, &.{ think_end, calls_start }) else 0;
    const reasoning = text[0..reason_end];
    if (thinking and !std.mem.startsWith(u8, text[reason_end..], think_end)) {
        return .{ .reasoning = reasoning, .content = "" };
    }
    const answer_start = reason_end + if (thinking) think_end.len else 0;
    const answer_end = visibleEnd(text, answer_start, &.{calls_start});
    return .{ .reasoning = reasoning, .content = text[answer_start..answer_end] };
}

fn expectShown(stream: *reply.Stream, visible: []const u8, thinking: bool) !void {
    const expected = reference(visible, thinking);
    const actual = stream.shown(visible, thinking);
    try std.testing.expectEqualStrings(expected.reasoning, actual.reasoning);
    try std.testing.expectEqualStrings(expected.content, actual.content);
}

fn check(text: []const u8, thinking: bool, chunk: usize, moves: bool) !void {
    const a = std.testing.allocator;
    var buffer = try a.alloc(u8, text.len);
    defer a.free(buffer);
    var stream: reply.Stream = .{};
    var end: usize = 0;
    try expectShown(&stream, buffer[0..end], thinking);
    while (end < text.len) {
        const next = @min(end + chunk, text.len);
        @memcpy(buffer[end..next], text[end..next]);
        if (moves) {
            const replacement = try a.alloc(u8, text.len);
            @memcpy(replacement[0..next], buffer[0..next]);
            @memset(buffer, 0xa5);
            a.free(buffer);
            buffer = replacement;
        }
        end = next;
        try expectShown(&stream, buffer[0..end], thinking);
        try expectShown(&stream, buffer[0..end], thinking);
    }
}

test "DeepSeek stream matches the previous visible prefixes at every byte cut and after each chunk" {
    const inputs = [_][]const u8{
        "",
        "München 🍵 北京 e\u{301}",
        "still thinking </thin",
        "pause\n\n<" ++ dsml ++ " call",
        "</think></think>answer",
        "misread </t</think> literal </think> and \n\n<" ++ dsml ++ " calZ",
        "near \n\n\n\n<" ++ dsml ++ " cal\n\n<" ++ dsml ++ " ca",
        "reason" ++ think_end ++ "answer\n\n< | DSML |=\"edit\"> raw",
        "reason\n" ++ think_end ++ "\n\n\n" ++ calls ++ think_end,
        "answer" ++ calls,
        "reason" ++ think_end ++ "answer" ++ calls,
        "reason" ++ calls ++ think_end ++ "later",
        "reason" ++ think_end ++ "answer" ++ calls_start ++ "> malformed",
        "reason" ++ think_end ++ "answer" ++ calls[0 .. calls.len - 5],
        "reason" ++ think_end ++ "answer" ++ calls ++ " trailing text",
    };
    for (inputs) |text| {
        for ([_]bool{ false, true }) |thinking| {
            for ([_]usize{ 1, 2, 3, 5, 8, 13, 21, 64, text.len + 1 }) |chunk| {
                try check(text, thinking, chunk, false);
                try check(text, thinking, chunk, true);
            }
        }
    }
}
