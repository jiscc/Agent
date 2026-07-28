package com.aiagent.llmserving;

import com.aiagent.llmserving.agent.AgentBackend;
import com.aiagent.llmserving.agent.OllamaAgent;
import com.aiagent.llmserving.agent.VllmAgent;
import com.aiagent.llmserving.benchmark.BenchmarkRunner;
import com.aiagent.llmserving.cli.CompatibilityCheck;
import com.aiagent.llmserving.config.AppConfig;
import com.aiagent.llmserving.model.StreamChunk;
import com.aiagent.llmserving.server.VllmServerLauncher;
import com.aiagent.llmserving.tools.ToolRegistry;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.*;

/**
 * Main application class — universal tool-calling agent.
 *
 * Auto-selects the best backend (vLLM if CUDA available, otherwise Ollama),
 * provides interactive and single-task modes with streaming support.
 *
 * Mirrors the Python main.py ToolCallingAgent + main() function.
 */
public class LlmServingApplication {

    private static final Logger log = LoggerFactory.getLogger(LlmServingApplication.class);

    private AgentBackend agent;
    private String backendType;

    public LlmServingApplication() {
        this(null);
    }

    public LlmServingApplication(String forceBackend) {
        this.backendType = forceBackend != null ? forceBackend : detectBestBackend();
        log.info("Initializing with backend: {}", backendType);
        initializeBackend();
    }

    // -----------------------------------------------------------------------
    // Backend detection & initialization
    // -----------------------------------------------------------------------

    private String detectBestBackend() {
        String os = System.getProperty("os.name").toLowerCase();

        // Check for CUDA on Linux/Windows
        if (os.contains("linux") || os.contains("win")) {
            try {
                ProcessBuilder pb = new ProcessBuilder("nvidia-smi");
                pb.redirectErrorStream(true);
                Process p = pb.start();
                int rc = p.waitFor();
                if (rc == 0) {
                    log.info("CUDA detected — will use vLLM");
                    return "vllm";
                }
            } catch (Exception ignored) {}
        }

        log.info("Using Ollama on {}", System.getProperty("os.name"));
        return "ollama";
    }

    private void initializeBackend() {
        if ("vllm".equals(backendType)) {
            System.out.println("  ⏳ 检测 vLLM 服务 (localhost:8000)...");
            // Quick health check — don't try to auto-start vLLM
            // (requires Python + vLLM installed; most users use Ollama instead)
            boolean vllmRunning = checkServerRunning(
                    AppConfig.getInstance().getVllmUrl() + "/health", 2);

            if (vllmRunning) {
                try {
                    agent = new VllmAgent();
                    System.out.println("  ✅ vLLM agent 初始化成功");
                    return;
                } catch (Exception e) {
                    System.out.println("  ⚠️ vLLM 连接失败: " + e.getMessage());
                }
            } else {
                System.out.println("  ℹ️ vLLM 服务未运行（需要 Python + vLLM + GPU）");
            }

            // vLLM not available — auto-fallback to Ollama
            System.out.println("  ⏳ 回退到 Ollama...");
            backendType = "ollama";
        }

        // Ollama
        System.out.println("  ⏳ 检测 Ollama 服务 (localhost:11434)...");
        boolean ollamaRunning = checkServerRunning(
                AppConfig.getInstance().getOllamaUrl() + "/api/tags", 3);

        if (!ollamaRunning) {
            System.out.println();
            System.out.println("=" .repeat(56));
            System.out.println("❌ Ollama 服务未运行！");
            System.out.println();
            System.out.println("请先完成以下步骤：");
            System.out.println();
            System.out.println("  1. 下载并安装 Ollama:");
            System.out.println("     https://ollama.com/download/windows");
            System.out.println();
            System.out.println("  2. 启动 Ollama 服务（二选一）：");
            System.out.println("     a) 从开始菜单启动 Ollama 应用");
            System.out.println("     b) 命令行运行: ollama serve");
            System.out.println();
            System.out.println("  3. 下载模型（只需一次）：");
            System.out.println("     ollama pull qwen3:0.6b");
            System.out.println();
            System.out.println("  4. 重新运行本程序:");
            System.out.println("     java -jar target/local-llm-serving-1.0.0.jar --backend ollama");
            System.out.println("=" .repeat(56));
            System.exit(1);
        }

        try {
            agent = new OllamaAgent();
            System.out.println("  ✅ Ollama agent 初始化成功");
        } catch (Exception e) {
            System.out.println("  ❌ Ollama 初始化失败: " + e.getMessage());
            System.out.println("  请确保已安装模型: ollama pull qwen3:0.6b");
            System.exit(1);
        }
    }

    /**
     * Quick connectivity check with a short timeout.
     */
    private boolean checkServerRunning(String url, int timeoutSeconds) {
        try {
            java.net.http.HttpClient client = java.net.http.HttpClient.newBuilder()
                    .connectTimeout(java.time.Duration.ofSeconds(timeoutSeconds))
                    .build();
            java.net.http.HttpRequest req = java.net.http.HttpRequest.newBuilder()
                    .uri(java.net.URI.create(url))
                    .timeout(java.time.Duration.ofSeconds(timeoutSeconds))
                    .GET().build();
            java.net.http.HttpResponse<String> resp = client.send(req,
                    java.net.http.HttpResponse.BodyHandlers.ofString());
            return resp.statusCode() == 200;
        } catch (Exception e) {
            return false;
        }
    }

    // -----------------------------------------------------------------------
    // Chat API
    // -----------------------------------------------------------------------

    public String chat(String message, boolean useTools, boolean stream) {
        if (stream) {
            // For streaming, collect all content chunks
            StringBuilder sb = new StringBuilder();
            Iterator<StreamChunk> chunks = chatStream(message, useTools);
            while (chunks.hasNext()) {
                StreamChunk c = chunks.next();
                if ("content".equals(c.getType())) {
                    sb.append((String) c.getContent());
                }
            }
            return sb.toString();
        }
        return agent.chat(message, useTools, 0.3, 2048);
    }

    public Iterator<StreamChunk> chatStream(String message, boolean useTools) {
        return agent.chatStream(message, useTools, 0.3, 2048);
    }

    public void resetConversation() {
        agent.resetConversation();
    }

    public String getBackendType() { return backendType; }

    // -----------------------------------------------------------------------
    // Sample tasks
    // -----------------------------------------------------------------------

    public static List<Map<String, String>> getSampleTasks() {
        return List.of(
                Map.of("name", "🕐 Current Time Check",
                        "description", "Get the current time in a specific city",
                        "task", "What is the current time in Vancouver?"),
                Map.of("name", "☀️ Simple Weather Check",
                        "description", "Get current weather for a single city",
                        "task", "What's the weather like in Vancouver right now?"),
                Map.of("name", "💵 Compound Interest Calculation",
                        "description", "Calculate compound interest using code interpreter",
                        "task", "Calculate the compound interest on $5,000 invested at 6% annual interest rate for 30 years, compounded monthly."),
                Map.of("name", "🌡️ Multi-City Weather Analysis",
                        "description", "Compare weather across multiple cities",
                        "task", """
                            Get the current weather for Tokyo, New York, London, Sydney, and Dubai.
                            Then:
                            1. Which city has the highest temperature?
                            2. Which city has the lowest humidity?
                            3. Convert all temperatures to Fahrenheit for comparison
                            4. Calculate the average temperature across all cities
                            """),
                Map.of("name", "💰 Complex Financial Analysis",
                        "description", "Multi-step financial calculation with currency conversion",
                        "task", """
                            A company has the following quarterly revenues:
                            - Q1: $2,500,000 USD
                            - Q2: €2,100,000 EUR
                            - Q3: £1,800,000 GBP
                            - Q4: ¥380,000,000 JPY

                            Please:
                            1. Convert all revenues to USD
                            2. Calculate the total annual revenue in USD
                            3. Determine the average quarterly revenue
                            4. Find which quarter had the highest revenue
                            5. If the company has a 20% profit margin, calculate the annual profit in USD
                            """),
                Map.of("name", "⏰ Global Time Zone Coordination",
                        "description", "Coordinate meeting times across time zones",
                        "task", """
                            We need to schedule a global meeting with offices in:
                            - San Francisco (PST)
                            - New York (EST)
                            - London (GMT/BST)
                            - Tokyo (JST)
                            - Sydney (AEST)

                            If the meeting is at 2 PM London time:
                            1. What time would it be in each city?
                            2. Is this during normal business hours (9 AM - 5 PM) for each location?
                            3. Suggest a better time that works for most offices
                            """)
        );
    }
}
