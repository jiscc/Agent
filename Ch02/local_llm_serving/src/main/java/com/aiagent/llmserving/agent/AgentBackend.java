package com.aiagent.llmserving.agent;

import com.aiagent.llmserving.model.StreamChunk;

import java.util.Iterator;

/**
 * Common interface for LLM backends (vLLM and Ollama).
 */
public interface AgentBackend {

    /**
     * Send a message and get a complete response (non-streaming).
     */
    String chat(String message, boolean useTools, double temperature, int maxTokens);

    /**
     * Send a message and stream the response. Returns an iterator of chunks
     * that include thinking, tool calls, tool results, and content.
     */
    Iterator<StreamChunk> chatStream(String message, boolean useTools,
                                     double temperature, int maxTokens);

    /**
     * Reset the conversation history.
     */
    void resetConversation();

    /**
     * Get the backend type name.
     */
    String getBackendType();
}
