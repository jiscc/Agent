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

/**
 * Ollama backend agent.
 *
 * Uses Ollama's OpenAI-compatible /v1/chat/completions endpoint for the most
 * consistent tool-calling experience (the native /api/chat API is also
 * supported via the {@code useNativeApi} flag).
 *
 * Default model: qwen3:0.6b
 */
public class OllamaAgent implements AgentBackend {

    private static final Logger log = LoggerFactory.getLogger(OllamaAgent.class);
    private static final ObjectMapper mapper = new ObjectMapper();

    private final OkHttpClient httpClient;
    private final String baseUrl;       // e.g. http://localhost:11434
    private final String openaiBaseUrl; // e.g. http://localhost:11434/v1
    private final String model;
    private final ToolRegistry toolRegistry;
    private final List<Message> conversationHistory = new ArrayList<>();
    private final boolean useNativeApi;

    public OllamaAgent() {
        this(AppConfig.getInstance().getOllamaModel(), false);
    }

    public OllamaAgent(String model) {
        this(model, false);
    }

    public OllamaAgent(String model, boolean useNativeApi) {
        AppConfig cfg = AppConfig.getInstance();
        this.baseUrl = cfg.getOllamaUrl();
        this.openaiBaseUrl = baseUrl + "/v1";
        this.model = model != null ? model : cfg.getOllamaModel();
        this.useNativeApi = useNativeApi;
        this.toolRegistry = new ToolRegistry();
        // Short connect timeout for CLI responsiveness; long read timeout for LLM generation
        this.httpClient = new OkHttpClient.Builder()
                .connectTimeout(5, TimeUnit.SECONDS)
                .readTimeout(300, TimeUnit.SECONDS)
                .writeTimeout(30, TimeUnit.SECONDS)
                .build();
        log.info("Initialized OllamaAgent with model: {} (native={})", this.model, useNativeApi);
        // Connectivity is verified by LlmServingApplication before construction
    }

    // -----------------------------------------------------------------------
    // Non-streaming chat
    // -----------------------------------------------------------------------

    @Override
    public String chat(String message, boolean useTools, double temperature, int maxTokens) {
        if (useNativeApi) {
            return chatNative(message, useTools, temperature);
        }
        return chatOpenAI(message, useTools, temperature, maxTokens);
    }

    private String chatOpenAI(String message, boolean useTools, double temperature, int maxTokens) {
        conversationHistory.add(new Message("user", message));

        int maxIterations = 10;
        for (int iteration = 0; iteration < maxIterations; iteration++) {
            log.info("Ollama ReAct iteration {}", iteration + 1);

            List<Message> messages = new ArrayList<>();
            messages.add(new Message("system", "You are a helpful assistant with tool calling capabilities."));
            messages.addAll(conversationHistory);

            Map<String, Object> body = new LinkedHashMap<>();
            body.put("model", model);
            body.put("messages", messages);
            body.put("temperature", temperature);
            body.put("max_tokens", maxTokens);
            if (useTools) {
                body.put("tools", toolRegistry.getToolSchemas());
                body.put("tool_choice", "auto");
            }

            try {
                String json = postJson(openaiBaseUrl + "/chat/completions", body);
                @SuppressWarnings("unchecked")
                Map<String, Object> resp = mapper.readValue(json, Map.class);

                List<Map<String, Object>> choices = (List<Map<String, Object>>) resp.get("choices");
                if (choices == null || choices.isEmpty()) return "Error: No response";

                Map<String, Object> msg = (Map<String, Object>) choices.get(0).get("message");
                String content = (String) msg.getOrDefault("content", "");
                List<Map<String, Object>> toolCalls = (List<Map<String, Object>>) msg.get("tool_calls");

                if (toolCalls != null && !toolCalls.isEmpty() && useTools) {
                    log.info("Model requested {} tool call(s)", toolCalls.size());

                    // Add assistant message with tool calls
                    Message asstMsg = new Message("assistant", content);
                    List<Message.ToolCall> tcList = new ArrayList<>();
                    for (Map<String, Object> tc : toolCalls) {
                        String id = (String) tc.get("id");
                        Map<String, Object> func = (Map<String, Object>) tc.get("function");
                        String name = (String) func.get("name");
                        Object args = func.get("arguments");
                        Map<String, Object> argsMap = parseArgs(args);
                        tcList.add(new Message.ToolCall(id, name, argsMap));
                    }
                    asstMsg.setToolCalls(tcList);
                    conversationHistory.add(asstMsg);

                    // Execute tools in parallel
                    List<Map<String, Object>> toolCallList = toolCalls;
                    List<String> results = executeToolsFromOpenAI(toolCallList);

                    // Add tool results
                    for (int i = 0; i < toolCallList.size(); i++) {
                        Map<String, Object> tc = toolCallList.get(i);
                        String tcId = (String) tc.get("id");
                        Message trMsg = new Message("tool", results.get(i));
                        trMsg.setToolCallId(tcId);
                        conversationHistory.add(trMsg);
                    }
                    // Continue loop
                } else {
                    conversationHistory.add(new Message("assistant", content));
                    return content;
                }

            } catch (Exception e) {
                log.error("Error in chat", e);
                return "Error: " + e.getMessage();
            }
        }
        return "Maximum reasoning steps reached.";
    }

    /**
     * Native Ollama /api/chat endpoint (non-streaming).
     */
    private String chatNative(String message, boolean useTools, double temperature) {
        conversationHistory.add(new Message("user", message));

        int maxIterations = 10;
        for (int iteration = 0; iteration < maxIterations; iteration++) {
            Map<String, Object> body = new LinkedHashMap<>();
            body.put("model", model);
            body.put("messages", conversationHistory);
            body.put("stream", false);
            body.put("options", Map.of("temperature", temperature));
            if (useTools) {
                body.put("tools", toolRegistry.getToolSchemas());
            }

            try {
                String json = postJson(baseUrl + "/api/chat", body);
                @SuppressWarnings("unchecked")
                Map<String, Object> resp = mapper.readValue(json, Map.class);

                Map<String, Object> msg = (Map<String, Object>) resp.get("message");
                String content = (String) msg.getOrDefault("content", "");
                List<Map<String, Object>> toolCalls = (List<Map<String, Object>>) msg.get("tool_calls");

                if (toolCalls != null && !toolCalls.isEmpty() && useTools) {
                    Message asstMsg = new Message("assistant", content);
                    List<Message.ToolCall> tcList = new ArrayList<>();
                    for (Map<String, Object> tc : toolCalls) {
                        Map<String, Object> func = (Map<String, Object>) tc.get("function");
                        String name = (String) func.get("name");
                        Object args = func.get("arguments");
                        Map<String, Object> argsMap = parseArgs(args);
                        tcList.add(new Message.ToolCall((String) tc.get("id"), name, argsMap));
                    }
                    asstMsg.setToolCalls(tcList);
                    conversationHistory.add(asstMsg);

                    List<String> results = executeToolsFromOpenAI(toolCalls);
                    for (int i = 0; i < results.size(); i++) {
                        Message trMsg = new Message("tool", results.get(i));
                        trMsg.setToolCallId((String) toolCalls.get(i).get("id"));
                        conversationHistory.add(trMsg);
                    }
                } else {
                    conversationHistory.add(new Message("assistant", content));
                    return content;
                }
            } catch (Exception e) {
                log.error("Error in native chat", e);
                return "Error: " + e.getMessage();
            }
        }
        return "Maximum reasoning steps reached.";
    }

    // -----------------------------------------------------------------------
    // Streaming chat
    // -----------------------------------------------------------------------

    @Override
    public Iterator<StreamChunk> chatStream(String message, boolean useTools,
                                            double temperature, int maxTokens) {
        conversationHistory.add(new Message("user", message));
        return new OllamaStreamIterator(useTools, temperature, maxTokens);
    }

    private class OllamaStreamIterator implements Iterator<StreamChunk> {

        private final boolean useTools;
        private final double temperature;
        private final int maxTokens;
        private final int maxIterations = 10;

        private final BlockingQueue<StreamChunk> chunkQueue = new LinkedBlockingQueue<>();
        private boolean finalAnswer = false;
        private int iteration = 0;
        private StreamChunk nextChunk = null;

        OllamaStreamIterator(boolean useTools, double temperature, int maxTokens) {
            this.useTools = useTools;
            this.temperature = temperature;
            this.maxTokens = maxTokens;
            startNextIteration();
        }

        private void startNextIteration() {
            if (iteration >= maxIterations) {
                chunkQueue.add(StreamChunk.error("Maximum iterations reached"));
                finalAnswer = true;
                return;
            }
            iteration++;

            List<Message> messages = new ArrayList<>();
            messages.add(new Message("system", "You are a helpful assistant."));
            messages.addAll(conversationHistory);

            Map<String, Object> body = new LinkedHashMap<>();
            body.put("model", model);
            body.put("messages", messages);
            body.put("temperature", temperature);
            body.put("max_tokens", maxTokens);
            body.put("stream", true);
            if (useTools) {
                body.put("tools", toolRegistry.getToolSchemas());
                body.put("tool_choice", "auto");
            }

            StringBuilder contentBuf = new StringBuilder();
            List<Map<String, Object>> pendingToolCalls = new ArrayList<>();
            boolean[] toolCallsDetected = {false};

            streamSse(openaiBaseUrl + "/chat/completions", body, new SseHandler() {
                @Override
                public void onChunk(String data) {
                    try {
                        @SuppressWarnings("unchecked")
                        Map<String, Object> chunk = mapper.readValue(data, Map.class);
                        List<Map<String, Object>> choices = (List<Map<String, Object>>) chunk.get("choices");
                        if (choices == null || choices.isEmpty()) return;

                        Map<String, Object> delta = (Map<String, Object>) choices.get(0).get("delta");
                        if (delta == null) return;

                        // Content
                        String contentDelta = (String) delta.get("content");
                        if (contentDelta != null) {
                            contentBuf.append(contentDelta);
                            chunkQueue.add(StreamChunk.content(contentDelta));
                        }

                        // Tool calls
                        List<Map<String, Object>> tcDelta = (List<Map<String, Object>>) delta.get("tool_calls");
                        if (tcDelta != null) {
                            toolCallsDetected[0] = true;
                            for (Map<String, Object> tc : tcDelta) {
                                Integer index = tc.get("index") != null ? ((Number) tc.get("index")).intValue() : null;
                                Map<String, Object> func = (Map<String, Object>) tc.get("function");
                                if (func != null) {
                                    String name = (String) func.get("name");
                                    String argsStr = (String) func.get("arguments");
                                    if (name != null) {
                                        // New tool call
                                        Map<String, Object> newTc = new LinkedHashMap<>();
                                        newTc.put("id", tc.getOrDefault("id", "call_" + pendingToolCalls.size()));
                                        newTc.put("function", new LinkedHashMap<>(Map.of("name", name, "arguments", argsStr != null ? argsStr : "")));
                                        pendingToolCalls.add(newTc);
                                        chunkQueue.add(StreamChunk.toolCall(name, Map.of()));
                                    } else if (index != null && index < pendingToolCalls.size() && argsStr != null) {
                                        // Accumulate arguments
                                        Map<String, Object> existing = pendingToolCalls.get(index);
                                        Map<String, Object> ef = (Map<String, Object>) existing.get("function");
                                        ef.put("arguments", (String) ef.getOrDefault("arguments", "") + argsStr);
                                    }
                                }
                            }
                        }
                    } catch (Exception e) {
                        log.error("Stream parse error", e);
                    }
                }

                @Override
                public void onComplete() {
                    if (toolCallsDetected[0] && !pendingToolCalls.isEmpty()) {
                        // Execute tools
                        List<String> results = executeToolsFromOpenAI(pendingToolCalls);
                        for (int i = 0; i < results.size(); i++) {
                            String r = results.get(i);
                            Map<String, Object> tc = pendingToolCalls.get(i);
                            Map<String, Object> f = (Map<String, Object>) tc.get("function");
                            chunkQueue.add(StreamChunk.toolResult(r));

                            Message trMsg = new Message("tool", r);
                            trMsg.setToolCallId((String) tc.get("id"));
                            conversationHistory.add(trMsg);
                        }

                        // Add assistant message
                        Message asstMsg = new Message("assistant", contentBuf.toString());
                        List<Message.ToolCall> tcList = new ArrayList<>();
                        for (Map<String, Object> tc : pendingToolCalls) {
                            Map<String, Object> f = (Map<String, Object>) tc.get("function");
                            tcList.add(new Message.ToolCall(
                                    (String) tc.get("id"),
                                    (String) f.get("name"),
                                    parseArgs(f.get("arguments"))));
                        }
                        asstMsg.setToolCalls(tcList);
                        conversationHistory.add(asstMsg);

                        // Continue ReAct loop
                        startNextIteration();
                    } else {
                        conversationHistory.add(new Message("assistant", contentBuf.toString()));
                        finalAnswer = true;
                        chunkQueue.add(StreamChunk.content(""));
                    }
                }

                @Override
                public void onError(Throwable t) {
                    log.error("Stream error", t);
                    chunkQueue.add(StreamChunk.error(t.getMessage()));
                    finalAnswer = true;
                }
            });
        }

        @Override
        public boolean hasNext() {
            if (nextChunk != null) return true;
            if (finalAnswer && chunkQueue.isEmpty()) return false;
            try {
                nextChunk = chunkQueue.poll(300, TimeUnit.SECONDS);
                if (nextChunk == null) return false;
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
            if (nextChunk == null && !hasNext()) throw new NoSuchElementException();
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
    public String getBackendType() { return "ollama"; }

    @SuppressWarnings("unchecked")
    private Map<String, Object> parseArgs(Object args) {
        if (args == null) return Map.of();
        if (args instanceof Map) return (Map<String, Object>) args;
        if (args instanceof String s) {
            try {
                return mapper.readValue(s, Map.class);
            } catch (Exception e) {
                return Map.of();
            }
        }
        return Map.of();
    }

    private List<String> executeToolsFromOpenAI(List<Map<String, Object>> toolCalls) {
        if (toolCalls.size() <= 1) {
            return toolCalls.stream().map(tc -> {
                Map<String, Object> func = (Map<String, Object>) tc.get("function");
                String name = (String) func.get("name");
                Map<String, Object> args = parseArgs(func.get("arguments"));
                return toolRegistry.executeTool(name, args);
            }).toList();
        }
        ExecutorService exec = Executors.newFixedThreadPool(toolCalls.size());
        try {
            List<Future<String>> futures = toolCalls.stream()
                    .map(tc -> {
                        Map<String, Object> func = (Map<String, Object>) tc.get("function");
                        String name = (String) func.get("name");
                        Map<String, Object> args = parseArgs(func.get("arguments"));
                        return exec.submit(() -> toolRegistry.executeTool(name, args));
                    }).toList();
            List<String> results = new ArrayList<>();
            for (Future<String> f : futures) {
                try { results.add(f.get()); } catch (Exception e) { results.add("{\"error\":\"" + e.getMessage() + "\"}"); }
            }
            return results;
        } finally {
            exec.shutdown();
        }
    }

    // -----------------------------------------------------------------------
    // HTTP helpers
    // -----------------------------------------------------------------------

    private String postJson(String url, Object body) throws IOException {
        String json = mapper.writeValueAsString(body);
        Request req = new Request.Builder()
                .url(url)
                .post(RequestBody.create(json, MediaType.parse("application/json")))
                .build();
        try (Response resp = httpClient.newCall(req).execute()) {
            if (!resp.isSuccessful()) {
                String err = resp.body() != null ? resp.body().string() : "";
                throw new IOException("HTTP " + resp.code() + ": " + err);
            }
            return resp.body() != null ? resp.body().string() : "{}";
        }
    }

    private void streamSse(String url, Object body, SseHandler handler) {
        try {
            String json = mapper.writeValueAsString(body);
            Request req = new Request.Builder()
                    .url(url)
                    .post(RequestBody.create(json, MediaType.parse("application/json")))
                    .build();

            EventSource.Factory factory = EventSources.createFactory(httpClient);
            factory.newEventSource(req, new EventSourceListener() {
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
                public void onFailure(EventSource es, Throwable t, okhttp3.Response resp) {
                    handler.onError(t != null ? t : new IOException("SSE failed: " + resp));
                }
            });
        } catch (Exception e) {
            handler.onError(e);
        }
    }

    interface SseHandler {
        void onChunk(String data);
        void onComplete();
        void onError(Throwable t);
    }
}
