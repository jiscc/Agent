package com.aiagent.llmserving.config;

import java.io.IOException;
import java.io.InputStream;
import java.util.Properties;

/**
 * Application configuration — mirrors the Python config.py.
 * Loads settings from application.properties with sensible defaults.
 */
public final class AppConfig {

    // --- Singleton ---
    private static final AppConfig INSTANCE = new AppConfig();

    public static AppConfig getInstance() {
        return INSTANCE;
    }

    // --- Model ---
    private final String modelName;
    private final String modelPath;

    // --- vLLM ---
    private final String vllmHost;
    private final int vllmPort;
    private final boolean enableAutoToolChoice;
    private final String toolCallParser;
    private final String chatTemplate;
    private final int maxModelLen;
    private final double gpuMemoryUtilization;
    private final String dtype;
    private final boolean enforceEager;

    // --- Ollama ---
    private final String ollamaHost;
    private final int ollamaPort;
    private final String ollamaModel;

    // --- OpenAI client ---
    private final String openaiApiBase;
    private final String openaiApiKey;

    // --- Tools ---
    private final boolean weatherEnabled;
    private final boolean calculatorEnabled;
    private final boolean currencyEnabled;
    private final boolean timeEnabled;

    // --- Logging ---
    private final String logLevel;

    private AppConfig() {
        Properties props = loadProperties();

        this.modelName = props.getProperty("model.name", "Qwen/Qwen3-0.6B");
        this.modelPath = props.getProperty("model.path", "");

        this.vllmHost = props.getProperty("vllm.host", "localhost");
        this.vllmPort = Integer.parseInt(props.getProperty("vllm.port", "8000"));
        this.enableAutoToolChoice = Boolean.parseBoolean(props.getProperty("vllm.enable-auto-tool-choice", "true"));
        this.toolCallParser = props.getProperty("vllm.tool-call-parser", "hermes");
        this.chatTemplate = props.getProperty("vllm.chat-template", "tool_use");
        this.maxModelLen = Integer.parseInt(props.getProperty("vllm.max-model-len", "8192"));
        this.gpuMemoryUtilization = Double.parseDouble(props.getProperty("vllm.gpu-memory-utilization", "0.9"));
        this.dtype = props.getProperty("vllm.dtype", "auto");
        this.enforceEager = Boolean.parseBoolean(props.getProperty("vllm.enforce-eager", "false"));

        this.ollamaHost = props.getProperty("ollama.host", "localhost");
        this.ollamaPort = Integer.parseInt(props.getProperty("ollama.port", "11434"));
        this.ollamaModel = props.getProperty("ollama.model", "qwen3:0.6b");

        this.openaiApiBase = props.getProperty("openai.api-base", "http://localhost:8000/v1");
        this.openaiApiKey = props.getProperty("openai.api-key", "EMPTY");

        this.weatherEnabled = Boolean.parseBoolean(props.getProperty("tools.weather.enabled", "true"));
        this.calculatorEnabled = Boolean.parseBoolean(props.getProperty("tools.calculator.enabled", "true"));
        this.currencyEnabled = Boolean.parseBoolean(props.getProperty("tools.currency.enabled", "true"));
        this.timeEnabled = Boolean.parseBoolean(props.getProperty("tools.time.enabled", "true"));

        this.logLevel = props.getProperty("logging.level.com.aiagent", "INFO");
    }

    private Properties loadProperties() {
        Properties props = new Properties();
        try (InputStream is = getClass().getClassLoader().getResourceAsStream("application.properties")) {
            if (is != null) {
                props.load(is);
            }
        } catch (IOException e) {
            System.err.println("Warning: Could not load application.properties, using defaults. " + e.getMessage());
        }
        // Override with system properties
        props.putAll(System.getProperties());
        return props;
    }

    // --- Getters ---

    public String getModelName() { return modelName; }
    public String getModelPath() { return modelPath; }

    public String getVllmHost() { return vllmHost; }
    public int getVllmPort() { return vllmPort; }
    public String getVllmUrl() { return "http://" + vllmHost + ":" + vllmPort; }
    public boolean isEnableAutoToolChoice() { return enableAutoToolChoice; }
    public String getToolCallParser() { return toolCallParser; }
    public String getChatTemplate() { return chatTemplate; }
    public int getMaxModelLen() { return maxModelLen; }
    public double getGpuMemoryUtilization() { return gpuMemoryUtilization; }
    public String getDtype() { return dtype; }
    public boolean isEnforceEager() { return enforceEager; }

    public String getOllamaHost() { return ollamaHost; }
    public int getOllamaPort() { return ollamaPort; }
    public String getOllamaUrl() { return "http://" + ollamaHost + ":" + ollamaPort; }
    public String getOllamaModel() { return ollamaModel; }

    public String getOpenaiApiBase() { return openaiApiBase; }
    public String getOpenaiApiKey() { return openaiApiKey; }

    public boolean isWeatherEnabled() { return weatherEnabled; }
    public boolean isCalculatorEnabled() { return calculatorEnabled; }
    public boolean isCurrencyEnabled() { return currencyEnabled; }
    public boolean isTimeEnabled() { return timeEnabled; }

    public String getLogLevel() { return logLevel; }
}
