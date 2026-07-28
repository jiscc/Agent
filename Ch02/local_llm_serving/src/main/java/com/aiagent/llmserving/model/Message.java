package com.aiagent.llmserving.model;

import com.fasterxml.jackson.annotation.JsonIgnore;
import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.annotation.JsonProperty;
import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.util.List;
import java.util.Map;

/**
 * OpenAI-compatible message model.
 */
@JsonInclude(JsonInclude.Include.NON_NULL)
public class Message {
    private String role;
    private String content;
    private String name;

    @JsonProperty("tool_calls")
    private List<ToolCall> toolCalls;

    @JsonProperty("tool_call_id")
    private String toolCallId;

    public Message() {}

    public Message(String role, String content) {
        this.role = role;
        this.content = content;
    }

    // --- Getters / Setters ---

    public String getRole() { return role; }
    public void setRole(String role) { this.role = role; }

    public String getContent() { return content; }
    public void setContent(String content) { this.content = content; }

    public String getName() { return name; }
    public void setName(String name) { this.name = name; }

    public List<ToolCall> getToolCalls() { return toolCalls; }
    public void setToolCalls(List<ToolCall> toolCalls) { this.toolCalls = toolCalls; }

    public String getToolCallId() { return toolCallId; }
    public void setToolCallId(String toolCallId) { this.toolCallId = toolCallId; }

    /**
     * A single tool call within an assistant message.
     */
    @JsonInclude(JsonInclude.Include.NON_NULL)
    public static class ToolCall {
        private String id;
        private String type = "function";
        private FunctionCall function;

        public ToolCall() {}

        public ToolCall(String id, String name, Object arguments) {
            this.id = id;
            this.function = new FunctionCall(name, arguments);
        }

        public String getId() { return id; }
        public void setId(String id) { this.id = id; }

        public String getType() { return type; }
        public void setType(String type) { this.type = type; }

        public FunctionCall getFunction() { return function; }
        public void setFunction(FunctionCall function) { this.function = function; }
    }

    /**
     * Function name + arguments pair inside a tool call.
     */
    @JsonInclude(JsonInclude.Include.NON_NULL)
    public static class FunctionCall {
        private String name;
        @JsonIgnore
        private Object arguments; // stored as Map or String; serialized as JSON string

        public FunctionCall() {}

        public FunctionCall(String name, Object arguments) {
            this.name = name;
            this.arguments = arguments;
        }

        public String getName() { return name; }
        public void setName(String name) { this.name = name; }

        @JsonIgnore
        public Object getArguments() { return arguments; }
        public void setArguments(Object arguments) { this.arguments = arguments; }

        /**
         * Serialize arguments as a JSON string — this is the format the
         * OpenAI API (and Ollama's compatible endpoint) expect.
         */
        @JsonProperty("arguments")
        public String getArgumentsAsString() {
            if (arguments instanceof String) return (String) arguments;
            try {
                return new ObjectMapper().writeValueAsString(arguments);
            } catch (JsonProcessingException e) {
                return "{}";
            }
        }
    }
}
