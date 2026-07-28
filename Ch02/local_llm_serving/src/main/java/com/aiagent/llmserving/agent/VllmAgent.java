package com.aiagent.llmserving.agent;

import com.aiagent.llmserving.config.AppConfig;
import com.aiagent.llmserving.model.Message;
import com.aiagent.llmserving.model.StreamChunk;
import com.aiagent.llmserving.model.ToolDefinition;
import com.aiagent.llmserving.tools.ToolRegistry;
import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import okhttp3.*;
import okhttp3.sse.EventSource;
import okhttp3.sse.EventSourceListener;
import okhttp3.sse.EventSources;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.util.*;
import java.util.concurrent.*;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * vLLM backend agent — uses the OpenAI-compatible /v1/chat/completions endpoint.
 * Parses tool calls from &lt;tool_call&gt; XML tags in the content (Qwen3 format).
 * Implements a ReAct loop: model → tool calls → execute → repeat until final answer.
 */
public class VllmAgent implements AgentBackend {

    private static final Logger log = LoggerFactory.getLogger(VllmAgent.class);
    private static final ObjectMapper mapper = new ObjectMapper();
    private static final Pattern TOOL_CALL_PATTERN =
            Pattern.compile("<tool_call>(.*?)</tool_call>", Pattern.DOTALL);

    private final OkHttpClient httpClient;
    private final String apiBase;
    private final String apiKey;
    private final String model;
    private final ToolRegistry toolRegistry;
    private final List<Message> conversationHistory = new ArrayList<>();

    public VllmAgent() {
        AppConfig cfg = AppConfig.getInstance();
        this.apiBase = cfg.getOpenaiApiBase();
        this.apiKey = cfg.getOpenaiApiKey();
        this.model = cfg.getModelName();
        this.toolRegistry = new ToolRegistry();
        this.httpClient = new OkHttpClient.Builder()
                .connectTimeout(5, TimeUnit.SECONDS)
                .readTimeout(300, TimeUnit.SECONDS)
                .writeTimeout(30, TimeUnit.SECONDS)
                .build();
        log.info("Initialized VllmAgent with server at {}", apiBase);
    }

    public VllmAgent(String apiBase, String apiKey, String model) {
        this.apiBase = apiBase;
        this.apiKey = apiKey;
        this.model = model;
        this.toolRegistry = new ToolRegistry();
        this.httpClient = new OkHttpClient.Builder()
                .connectTimeout(5, TimeUnit.SECONDS)
                .readTimeout(300, TimeUnit.SECONDS)
                .writeTimeout(60, TimeUnit.SECONDS)
                .build();
    }

    // -----------------------------------------------------------------------
    // Non-streaming chat with ReAct loop
    // -----------------------------------------------------------------------

    @Override
    public String chat(String message, boolean useTools, double temperature, int maxTokens) {
        conversationHistory.add(new Message("user", message));

        int maxIterations = 10;
        for (int iteration = 0; iteration < maxIterations; iteration++) {
            log.info("ReAct iteration {}", iteration + 1);

            List<Message> messages = buildMessages(useTools);

            Map<String, Object> requestBody = new LinkedHashMap<>();
            requestBody.put("model", model);
            requestBody.put("messages", messages);
            requestBody.put("temperature", temperature);
            requestBody.put("max_tokens", maxTokens);
            if (useTools) {
                requestBody.put("tools", toolRegistry.getToolSchemas());
                requestBody.put("tool_choice", "auto");
            }

            try {
                String responseJson = postJson(apiBase + "/chat/completions", requestBody);
                @SuppressWarnings("unchecked")
                Map<String, Object> response = mapper.readValue(responseJson, Map.class);

                List<Map<String, Object>> choices = (List<Map<String, Object>>) response.get("choices");
                if (choices == null || choices.isEmpty()) {
                    log.error("No choices in response: {}", responseJson);
                    return "Error: No response from model";
                }

                Map<String, Object> choice = choices.get(0);
                Map<String, Object> assistantMsg = (Map<String, Object>) choice.get("message");
                String content = (String) assistantMsg.getOrDefault("content", "");

                // Try to parse tool calls from content
                List<ParsedToolCall> parsedCalls = parseToolCalls(content);

                if (!parsedCalls.isEmpty() && useTools) {
                    log.info("Model requested {} tool call(s)", parsedCalls.size());

                    // Build tool_calls list for history
                    List<Message.ToolCall> toolCalls = new ArrayList<>();
                    for (ParsedToolCall pc : parsedCalls) {
                        toolCalls.add(new Message.ToolCall(pc.id, pc.name, pc.arguments));
                    }

                    Message assistantHistoryMsg = new Message("assistant", content);
                    assistantHistoryMsg.setToolCalls(toolCalls);
                    conversationHistory.add(assistantHistoryMsg);

                    // Execute tools in parallel
                    List<String> results = executeToolsInParallel(parsedCalls);

                    // Add tool results to history
                    for (int i = 0; i < parsedCalls.size(); i++) {
                        ParsedToolCall pc = parsedCalls.get(i);
                        String result = results.get(i);
                        String toolResponse = "<tool_response>\n" + result + "\n</tool_response>";
                        Message toolMsg = new Message("user", toolResponse);
                        toolMsg.setName(pc.name);
                        conversationHistory.add(toolMsg);
                    }
                    // Continue ReAct loop
                } else {
                    // No tool calls — final answer
                    conversationHistory.add(new Message("assistant", content));
                    return content;
                }

            } catch (Exception e) {
                log.error("Error in chat", e);
                return "Error: " + e.getMessage();
            }
        }

        log.warn("Maximum iterations reached in ReAct loop");
        return "I've reached the maximum number of reasoning steps.";
    }

    // -----------------------------------------------------------------------
    // Streaming chat with ReAct loop
    // -----------------------------------------------------------------------

    @Override
    public Iterator<StreamChunk> chatStream(String message, boolean useTools,
                                            double temperature, int maxTokens) {
        conversationHistory.add(new Message("user", message));
        return new ReActStreamIterator(useTools, temperature, maxTokens);
    }

    /**
     * Iterator that drives the ReAct loop for streaming — each call to next()
     * may trigger additional API calls (tool execution) transparently.
     */
    private class ReActStreamIterator implements Iterator<StreamChunk> {

        private final boolean useTools;
        private final double temperature;
        private final int maxTokens;
        private final int maxIterations = 10;

        // Current stream state
        private BlockingQueue<StreamChunk> chunkQueue = new LinkedBlockingQueue<>();
        private boolean streamDone = false;
        private boolean finalAnswer = false;
        private int iteration = 0;
        private StreamChunk nextChunk = null;

        ReActStreamIterator(boolean useTools, double temperature, int maxTokens) {
            this.useTools = useTools;
            this.temperature = temperature;
            this.maxTokens = maxTokens;
            startNextIteration();
        }

        private void startNextIteration() {
            if (iteration >= maxIterations) {
                chunkQueue.add(StreamChunk.error("Maximum iterations reached in ReAct loop"));
                finalAnswer = true;
                streamDone = true;
                return;
            }
            iteration++;
            log.info("ReAct stream iteration {}", iteration);

            List<Message> messages = buildMessages(useTools);
            Map<String, Object> requestBody = new LinkedHashMap<>();
            requestBody.put("model", model);
            requestBody.put("messages", messages);
            requestBody.put("temperature", temperature);
            requestBody.put("max_tokens", maxTokens);
            requestBody.put("stream", true);
            requestBody.put("stream_options", Map.of("include_usage", true));
            if (useTools) {
                requestBody.put("tools", toolRegistry.getToolSchemas());
                requestBody.put("tool_choice", "auto");
            }

            streamSse(apiBase + "/chat/completions", requestBody, new SseHandler() {
                final StringBuilder contentBuf = new StringBuilder();
                final StringBuilder toolCallBuf = new StringBuilder();
                final List<ParsedToolCall> pendingToolCalls = new ArrayList<>();
                boolean toolCallsDetected = false;

                @Override
                public void onChunk(String data) {
                    try {
                        @SuppressWarnings("unchecked")
                        Map<String, Object> chunk = mapper.readValue(data, Map.class);

                        List<Map<String, Object>> choices = (List<Map<String, Object>>) chunk.get("choices");
                        if (choices == null || choices.isEmpty()) return;

                        Map<String, Object> deltaMap = (Map<String, Object>) choices.get(0).get("delta");
                        if (deltaMap == null) return;

                        String contentDelta = (String) deltaMap.get("content");
                        if (contentDelta != null) {
                            contentBuf.append(contentDelta);

                            // Accumulate in buffer and check for tool calls / thinking
                            String buf = toolCallBuf + contentDelta;

                            // Handle thinking tags
                            if (buf.contains("<think>") || (toolCallBuf.length() > 0 && toolCallBuf.indexOf("</think>") < 0)) {
                                // Extract thinking content
                                Pattern thinkPat = Pattern.compile("<think>(.*?)(?:</think>|$)", Pattern.DOTALL);
                                Matcher tm = thinkPat.matcher(buf);
                                int lastEnd = 0;
                                while (tm.find()) {
                                    String thinking = tm.group(1);
                                    if (thinking != null && !thinking.isEmpty()) {
                                        for (char c : thinking.toCharArray()) {
                                            chunkQueue.add(StreamChunk.thinking(String.valueOf(c)));
                                        }
                                    }
                                    lastEnd = tm.end();
                                }
                                // Remove processed content
                                if (buf.contains("</think>")) {
                                    buf = buf.substring(buf.lastIndexOf("</think>") + 8);
                                } else {
                                    buf = buf.substring(lastEnd);
                                }
                                toolCallBuf.setLength(0);
                                toolCallBuf.append(buf);
                            }

                            // Handle tool calls
                            while (buf.contains("</tool_call>")) {
                                Matcher tcm = TOOL_CALL_PATTERN.matcher(buf);
                                if (tcm.find()) {
                                    toolCallsDetected = true;
                                    try {
                                        @SuppressWarnings("unchecked")
                                        Map<String, Object> toolData = mapper.readValue(tcm.group(1).trim(), Map.class);
                                        String name = (String) toolData.get("name");
                                        @SuppressWarnings("unchecked")
                                        Map<String, Object> arguments = (Map<String, Object>) toolData.get("arguments");
                                        if (arguments == null) arguments = Map.of();

                                        ParsedToolCall ptc = new ParsedToolCall(
                                                UUID.randomUUID().toString().substring(0, 8),
                                                name, arguments);
                                        pendingToolCalls.add(ptc);
                                        chunkQueue.add(StreamChunk.toolCall(name, arguments));
                                    } catch (Exception e) {
                                        log.error("Tool call parse error", e);
                                        chunkQueue.add(StreamChunk.error("Tool call parse error: " + e.getMessage()));
                                    }
                                    buf = buf.substring(tcm.end());
                                } else {
                                    break;
                                }
                            }
                            toolCallBuf.setLength(0);
                            toolCallBuf.append(buf);

                            // If no special tags, yield as content
                            if (!buf.contains("<tool_call>") && !buf.contains("<think>")
                                    && !buf.contains("</tool_call>") && !buf.contains("</think>")) {
                                chunkQueue.add(StreamChunk.content(contentDelta));
                            }
                        }
                    } catch (Exception e) {
                        log.error("Error parsing stream chunk", e);
                    }
                }

                @Override
                public void onComplete() {
                    // Execute all pending tool calls in parallel
                    if (!pendingToolCalls.isEmpty()) {
                        List<String> results = executeToolsInParallel(pendingToolCalls);
                        for (int i = 0; i < pendingToolCalls.size(); i++) {
                            ParsedToolCall ptc = pendingToolCalls.get(i);
                            String result = results.get(i);
                            chunkQueue.add(StreamChunk.toolResult(result));
                            Message toolMsg = new Message("user",
                                    "<tool_response>\n" + result + "\n</tool_response>");
                            toolMsg.setName(ptc.name);
                            conversationHistory.add(toolMsg);
                        }
                    }

                    // Save assistant message to history
                    String fullContent = contentBuf.toString();
                    Message asstMsg = new Message("assistant", fullContent);
                    if (toolCallsDetected && !pendingToolCalls.isEmpty()) {
                        List<Message.ToolCall> tcList = new ArrayList<>();
                        for (ParsedToolCall ptc : pendingToolCalls) {
                            tcList.add(new Message.ToolCall(ptc.id, ptc.name, ptc.arguments));
                        }
                        asstMsg.setToolCalls(tcList);
                    }
                    conversationHistory.add(asstMsg);

                    if (toolCallsDetected && !pendingToolCalls.isEmpty()) {
                        // Continue ReAct loop
                        streamDone = false;
                        startNextIteration();
                    } else {
                        // Final answer reached
                        finalAnswer = true;
                        streamDone = true;
                        chunkQueue.add(StreamChunk.content("")); // sentinel
                    }
                }

                @Override
                public void onError(Throwable t) {
                    log.error("SSE stream error", t);
                    chunkQueue.add(StreamChunk.error("Stream error: " + t.getMessage()));
                    finalAnswer = true;
                    streamDone = true;
                }
            });
        }

        @Override
        public boolean hasNext() {
            if (nextChunk != null) return true;
            if (finalAnswer && chunkQueue.isEmpty()) return false;

            try {
                // Poll with a reasonable timeout
                nextChunk = chunkQueue.poll(300, TimeUnit.SECONDS);
                if (nextChunk == null) return false;
                // Skip empty sentinel content chunks
                if ("content".equals(nextChunk.getType()) && "".equals(nextChunk.getContent())) {
                    nextChunk = null;
                    return hasNext();
                }
                return true;
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return false;
            }
        }

        @Override
        public StreamChunk next() {
            if (nextChunk == null && !hasNext()) {
                throw new NoSuchElementException();
            }
            StreamChunk c = nextChunk;
            nextChunk = null;
            return c;
        }
    }

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    @Override
    public void resetConversation() {
        conversationHistory.clear();
        log.info("Conversation history reset");
    }

    @Override
    public String getBackendType() { return "vllm"; }

    private List<Message> buildMessages(boolean useTools) {
        List<Message> msgs = new ArrayList<>();
        if (useTools) {
            msgs.add(new Message("system", formatSystemPromptWithTools()));
        } else {
            msgs.add(new Message("system", "You are a helpful assistant."));
        }
        msgs.addAll(conversationHistory);
        return msgs;
    }

    private String formatSystemPromptWithTools() {
        try {
            String toolsJson = mapper.writerWithDefaultPrettyPrinter()
                    .writeValueAsString(toolRegistry.getToolSchemas());
            return """
                # Tools

                You may call one or more functions to assist with the user query.

                You are provided with function signatures within <tools></tools> XML tags:
                <tools>
                %s
                </tools>

                For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
                <tool_call>
                {"name": <function-name>, "arguments": <args-json-object>}
                </tool_call>

                You are a helpful assistant that can use tools to answer questions and perform tasks.
                When you need to use a tool, generate the appropriate tool call.
                After receiving tool results, use them to provide a comprehensive answer to the user.
                """.formatted(toolsJson);
        } catch (JsonProcessingException e) {
            return "You are a helpful assistant with tool access.";
        }
    }

    record ParsedToolCall(String id, String name, Map<String, Object> arguments) {}

    private List<ParsedToolCall> parseToolCalls(String content) {
        List<ParsedToolCall> calls = new ArrayList<>();
        if (content == null) return calls;

        Matcher m = TOOL_CALL_PATTERN.matcher(content);
        while (m.find()) {
            try {
                @SuppressWarnings("unchecked")
                Map<String, Object> data = mapper.readValue(m.group(1).trim(), Map.class);
                String name = (String) data.get("name");
                @SuppressWarnings("unchecked")
                Map<String, Object> args = (Map<String, Object>) data.get("arguments");
                if (args == null) args = Map.of();
                if (name != null) {
                    calls.add(new ParsedToolCall(UUID.randomUUID().toString().substring(0, 8), name, args));
                }
            } catch (Exception e) {
                log.warn("Failed to parse tool call: {}", e.getMessage());
            }
        }
        return calls;
    }

    private List<String> executeToolsInParallel(List<ParsedToolCall> calls) {
        if (calls.size() <= 1) {
            return calls.stream()
                    .map(c -> toolRegistry.executeTool(c.name, c.arguments))
                    .toList();
        }
        ExecutorService executor = Executors.newFixedThreadPool(calls.size());
        try {
            List<Future<String>> futures = calls.stream()
                    .map(c -> executor.submit(() -> toolRegistry.executeTool(c.name, c.arguments)))
                    .toList();
            List<String> results = new ArrayList<>();
            for (Future<String> f : futures) {
                try {
                    results.add(f.get());
                } catch (Exception e) {
                    results.add("{\"error\": \"" + e.getMessage() + "\"}");
                }
            }
            return results;
        } finally {
            executor.shutdown();
        }
    }

    // -----------------------------------------------------------------------
    // HTTP helpers
    // -----------------------------------------------------------------------

    private String postJson(String url, Object body) throws IOException {
        String json = mapper.writeValueAsString(body);
        Request request = new Request.Builder()
                .url(url)
                .post(RequestBody.create(json, MediaType.parse("application/json")))
                .header("Authorization", "Bearer " + apiKey)
                .build();
        try (Response response = httpClient.newCall(request).execute()) {
            if (!response.isSuccessful()) {
                String errBody = response.body() != null ? response.body().string() : "";
                throw new IOException("HTTP " + response.code() + ": " + errBody);
            }
            return response.body() != null ? response.body().string() : "{}";
        }
    }

    /**
     * SSE streaming using OkHttp's SSE support.
     */
    private void streamSse(String url, Object body, SseHandler handler) {
        try {
            String json = mapper.writeValueAsString(body);
            Request request = new Request.Builder()
                    .url(url)
                    .post(RequestBody.create(json, MediaType.parse("application/json")))
                    .header("Authorization", "Bearer " + apiKey)
                    .build();

            EventSource.Factory factory = EventSources.createFactory(httpClient);
            EventSource eventSource = factory.newEventSource(request, new EventSourceListener() {
                @Override
                public void onEvent(EventSource es, String id, String type, String data) {
                    if ("[DONE]".equals(data.trim())) {
                        handler.onComplete();
                        return;
                    }
                    handler.onChunk(data);
                }

                @Override
                public void onClosed(EventSource es) {
                    handler.onComplete();
                }

                @Override
                public void onFailure(EventSource es, Throwable t, okhttp3.Response response) {
                    handler.onError(t != null ? t : new IOException("SSE connection failed: " + response));
                }
            });

            // For this implementation, we rely on synchronous blocking via the queue
            // The EventSource runs on OkHttp's daemon thread
            // We need to wait for it to complete
            // This is handled by the ReActStreamIterator polling the queue

        } catch (Exception e) {
            handler.onError(e);
        }
    }

    /**
     * Callback interface for SSE event handling.
     */
    interface SseHandler {
        void onChunk(String data);
        void onComplete();
        void onError(Throwable t);
    }
}
