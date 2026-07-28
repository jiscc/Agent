package com.aiagent.llmserving.model;

import com.fasterxml.jackson.annotation.JsonInclude;

import java.util.Map;

/**
 * A single streaming chunk yielded by the agent to the UI.
 * Mirrors the Python stream-chunk dict: {"type": "...", "content": ...}
 */
@JsonInclude(JsonInclude.Include.NON_NULL)
public class StreamChunk {
    private String type;   // "thinking", "tool_call", "tool_result", "content", "error"
    private Object content;

    public StreamChunk() {}

    public StreamChunk(String type, Object content) {
        this.type = type;
        this.content = content;
    }

    public String getType() { return type; }
    public void setType(String type) { this.type = type; }

    public Object getContent() { return content; }
    public void setContent(Object content) { this.content = content; }

    // --- Factory methods for ergonomic use ---

    public static StreamChunk thinking(String text) {
        return new StreamChunk("thinking", text);
    }

    @SuppressWarnings("unchecked")
    public static StreamChunk toolCall(String name, Map<String, Object> arguments) {
        return new StreamChunk("tool_call", Map.of("name", name, "arguments", arguments));
    }

    public static StreamChunk toolResult(String result) {
        return new StreamChunk("tool_result", result);
    }

    public static StreamChunk content(String text) {
        return new StreamChunk("content", text);
    }

    public static StreamChunk error(String text) {
        return new StreamChunk("error", text);
    }
}
