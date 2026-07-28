package com.aiagent.llmserving.cli;

import com.aiagent.llmserving.LlmServingApplication;
import com.aiagent.llmserving.benchmark.BenchmarkRunner;
import com.aiagent.llmserving.config.AppConfig;
import com.aiagent.llmserving.model.StreamChunk;
import com.aiagent.llmserving.tools.ToolRegistry;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

/**
 * Main CLI entry point — mirrors Python main.py's main() + interactive_mode().
 *
 * Usage:
 *   java -jar local-llm-serving.jar [OPTIONS]
 *
 * Options:
 *   --mode interactive|single   Execution mode (default: interactive)
 *   --task "..."                Task for single mode
 *   --backend vllm|ollama|auto  Force backend (default: auto)
 *   --info                      Show system info and exit
 *   --stream / --no-stream      Enable/disable streaming (default: stream)
 *   --benchmark                 Run benchmarks
 *   --bench-scenario all|throughput|kv-cache|batching
 *   --output results.json       Save benchmark results to file
 *   --compat                    Run compatibility check
 */
public class MainCli {

    private static final ObjectMapper mapper = new ObjectMapper();

    public static void main(String[] args) {
        // Parse arguments
        Map<String, String> opts = parseArgs(args);

        // Print header
        System.out.println("=" .repeat(60));
        System.out.println("🚀 Universal Tool Calling Agent (Java)");
        System.out.println("=" .repeat(60));

        // --info
        if (opts.containsKey("info")) {
            printSystemInfo();
            return;
        }

        // --compat
        if (opts.containsKey("compat")) {
            CompatibilityCheck cc = new CompatibilityCheck();
            cc.printSystemInfo();
            cc.printRecommendations();
            return;
        }

        // --benchmark
        if (opts.containsKey("benchmark")) {
            runBenchmarks(opts);
            return;
        }

        // Initialize the application
        String backend = opts.getOrDefault("backend", "auto");
        System.out.println("\n⚙️  Initializing agent...");

        LlmServingApplication app;
        try {
            app = new LlmServingApplication("auto".equals(backend) ? null : backend);
        } catch (Exception e) {
            System.err.println("❌ Failed to initialize: " + e.getMessage());
            System.exit(1);
            return;
        }
        System.out.println("✅ Agent ready! Using " + app.getBackendType() + " backend");

        String mode = opts.getOrDefault("mode", "interactive");
        boolean stream = !opts.containsKey("no-stream");

        if ("single".equals(mode)) {
            runSingleMode(app, opts, stream);
        } else {
            runInteractiveMode(app, stream);
        }
    }

    // ========================================================================
    // Argument parsing
    // ========================================================================

    private static Map<String, String> parseArgs(String[] args) {
        Map<String, String> opts = new LinkedHashMap<>();
        for (int i = 0; i < args.length; i++) {
            String arg = args[i];
            if (arg.startsWith("--")) {
                String key = arg.substring(2);
                if (i + 1 < args.length && !args[i + 1].startsWith("--")) {
                    opts.put(key, args[++i]);
                } else {
                    opts.put(key, "true");
                }
            }
        }
        return opts;
    }

    // ========================================================================
    // System info
    // ========================================================================

    private static void printSystemInfo() {
        System.out.println("\n📊 System Information:");
        System.out.println("  Platform: " + System.getProperty("os.name") + " " + System.getProperty("os.version"));
        System.out.println("  Architecture: " + System.getProperty("os.arch"));
        System.out.println("  Java: " + System.getProperty("java.version"));

        // CUDA
        try {
            ProcessBuilder pb = new ProcessBuilder("nvidia-smi",
                    "--query-gpu=name", "--format=csv,noheader");
            pb.redirectErrorStream(true);
            Process p = pb.start();
            String output = new String(p.getInputStream().readAllBytes()).trim();
            if (p.waitFor() == 0 && !output.isEmpty()) {
                System.out.println("  CUDA: ✅ Available (GPU: " + output + ")");
            } else {
                System.out.println("  CUDA: ❌ Not available");
            }
        } catch (Exception e) {
            System.out.println("  CUDA: ❌ Not available");
        }
    }

    // ========================================================================
    // Single task mode
    // ========================================================================

    private static void runSingleMode(LlmServingApplication app, Map<String, String> opts, boolean stream) {
        String task = opts.get("task");
        if (task == null || task.isBlank()) {
            // Show sample selection
            var samples = LlmServingApplication.getSampleTasks();
            System.out.println("\n📋 Available sample tasks:");
            for (int i = 0; i < samples.size(); i++) {
                System.out.println("\n" + (i + 1) + ". " + samples.get(i).get("name"));
                System.out.println("   " + samples.get(i).get("description"));
            }

            System.out.println("\n" + "=" .repeat(60));
            System.out.print("\nSelect a task number (1-" + samples.size() + ") or 'q' to quit: ");
            Scanner scanner = new Scanner(System.in);
            String choice = scanner.nextLine().trim();
            if ("q".equalsIgnoreCase(choice)) return;

            try {
                int num = Integer.parseInt(choice);
                if (num < 1 || num > samples.size()) {
                    System.out.println("Invalid selection.");
                    return;
                }
                var selected = samples.get(num - 1);
                System.out.println("\n✅ Selected: " + selected.get("name"));
                System.out.println("\nTask details:");
                System.out.println("-".repeat(40));
                System.out.println(selected.get("task"));
                System.out.println("-".repeat(40));

                System.out.print("\nRun this task? (y/n): ");
                if (!"y".equalsIgnoreCase(scanner.nextLine().trim())) {
                    System.out.println("Task cancelled.");
                    return;
                }
                task = selected.get("task");
            } catch (NumberFormatException e) {
                System.out.println("Invalid input.");
                return;
            }
        }

        runTask(app, task, stream);
    }

    private static void runTask(LlmServingApplication app, String task, boolean stream) {
        System.out.println("\n" + "=" .repeat(60));
        System.out.println("TASK EXECUTION");
        System.out.println("=" .repeat(60));
        System.out.println("\n📋 Task: " + task);
        System.out.println("-".repeat(60));

        try {
            if (stream) {
                System.out.println("\n⏳ Processing (streaming)...\n");
                streamResponse(app, task);
            } else {
                System.out.println("\n⏳ Processing...");
                String response = app.chat(task, true, false);
                System.out.println("\n🤖 Assistant: " + response);
            }
        } catch (Exception e) {
            System.err.println("\n❌ Error: " + e.getMessage());
        }
    }

    // ========================================================================
    // Interactive mode
    // ========================================================================

    private static void runInteractiveMode(LlmServingApplication app, boolean stream) {
        System.out.println("\n" + "=" .repeat(60));
        System.out.println("💬 INTERACTIVE MODE" + (stream ? " (STREAMING)" : ""));
        System.out.println("=" .repeat(60));
        System.out.println("\nYou can now chat with the AI agent. It has access to various tools:");

        // Show available tools
        ToolRegistry registry = new ToolRegistry();
        var tools = registry.getToolSchemas();
        System.out.println("\n📦 Available Tools:");
        for (int i = 0; i < tools.size(); i++) {
            var func = tools.get(i).getFunction();
            System.out.println("  " + (i + 1) + ". " + func.getName() + ": " + func.getDescription());
        }

        System.out.println("\n💡 Commands:");
        System.out.println("  /reset      - Reset conversation");
        System.out.println("  /tools      - Show available tools");
        System.out.println("  /samples    - Show sample tasks");
        System.out.println("  /sample <n> - Run sample task number n");
        System.out.println("  /stream     - Toggle streaming mode");
        System.out.println("  /help       - Show this help");
        System.out.println("  /exit       - Exit the program");
        System.out.println("-".repeat(60));

        Scanner scanner = new Scanner(System.in);
        boolean streamingEnabled = stream;

        while (true) {
            try {
                System.out.print("\n👤 You: ");
                String input = scanner.nextLine().trim();
                if (input.isEmpty()) continue;

                // Handle commands
                if ("/exit".equalsIgnoreCase(input) || "quit".equalsIgnoreCase(input)) {
                    System.out.println("👋 Goodbye!");
                    break;
                }
                if ("/reset".equalsIgnoreCase(input)) {
                    app.resetConversation();
                    System.out.println("✅ Conversation reset");
                    continue;
                }
                if ("/tools".equalsIgnoreCase(input)) {
                    System.out.println("\n📦 Available Tools:");
                    for (int i = 0; i < tools.size(); i++) {
                        var func = tools.get(i).getFunction();
                        System.out.println("  " + (i + 1) + ". " + func.getName() + ": " + func.getDescription());
                    }
                    continue;
                }
                if ("/samples".equalsIgnoreCase(input)) {
                    showSamples();
                    continue;
                }
                if (input.toLowerCase().startsWith("/sample ")) {
                    try {
                        int num = Integer.parseInt(input.substring(8).trim());
                        var samples = LlmServingApplication.getSampleTasks();
                        if (num >= 1 && num <= samples.size()) {
                            var selected = samples.get(num - 1);
                            System.out.println("\n🎯 Running Sample: " + selected.get("name"));
                            System.out.println("Task: " + selected.get("task"));
                            System.out.println("-".repeat(60));
                            input = selected.get("task");
                            // Fall through to processing
                        } else {
                            System.out.println("❌ Invalid sample number. Use /samples to see available samples.");
                            continue;
                        }
                    } catch (NumberFormatException e) {
                        System.out.println("❌ Invalid format. Use: /sample <number>");
                        continue;
                    }
                }
                if ("/help".equalsIgnoreCase(input)) {
                    System.out.println("\n💡 Commands:");
                    System.out.println("  /reset /tools /samples /sample <n> /stream /help /exit");
                    continue;
                }
                if ("/stream".equalsIgnoreCase(input)) {
                    streamingEnabled = !streamingEnabled;
                    System.out.println("✅ Streaming " + (streamingEnabled ? "enabled" : "disabled"));
                    continue;
                }

                // Process user input
                if (streamingEnabled) {
                    System.out.println("\n⏳ Processing (streaming)...\n");
                    streamResponse(app, input);
                } else {
                    System.out.println("\n⏳ Processing...");
                    String response = app.chat(input, true, false);
                    System.out.println("🤖 Assistant: " + response);
                }

            } catch (Exception e) {
                System.err.println("❌ Error: " + e.getMessage());
            }
        }
    }

    // ========================================================================
    // Streaming display
    // ========================================================================

    private static void streamResponse(LlmServingApplication app, String message) {
        boolean thinkingShown = false;
        boolean toolsShown = false;
        boolean responseStarted = false;
        String lastChunkType = null;

        Iterator<StreamChunk> chunks = app.chatStream(message, true);
        while (chunks.hasNext()) {
            StreamChunk chunk = chunks.next();
            String type = chunk.getType();
            Object content = chunk.getContent();

            switch (type) {
                case "thinking" -> {
                    if (!thinkingShown) {
                        System.out.print("🧠 Thinking: ");
                        thinkingShown = true;
                    }
                    // Gray text for thinking
                    System.out.print("\033[90m" + content + "\033[0m");
                }
                case "tool_call" -> {
                    if (!toolsShown) {
                        System.out.println("\n🔧 Tool Calls:");
                        toolsShown = true;
                    }
                    @SuppressWarnings("unchecked")
                    Map<String, Object> tc = (Map<String, Object>) content;
                    System.out.println("  → " + tc.getOrDefault("name", "unknown")
                            + ": " + tc.getOrDefault("arguments", "{}"));
                    responseStarted = false;
                }
                case "tool_result" -> {
                    String resultStr = String.valueOf(content);
                    // Truncate long results
                    if (resultStr.length() > 120) resultStr = resultStr.substring(0, 120) + "...";
                    System.out.println("    ✓ " + resultStr);
                    responseStarted = false;
                }
                case "content" -> {
                    String text = (String) content;
                    if (!responseStarted) {
                        if ("tool_result".equals(lastChunkType) || "tool_call".equals(lastChunkType)) {
                            System.out.println("\n🤖 Assistant: ");
                        } else if (thinkingShown || toolsShown) {
                            System.out.print("\n🤖 Assistant: ");
                        } else {
                            System.out.print("🤖 Assistant: ");
                        }
                        responseStarted = true;
                    }
                    System.out.print(text);
                }
                case "error" -> System.out.println("\n❌ Error: " + content);
            }
            lastChunkType = type;
        }
        System.out.println("\n" + "-".repeat(40));
    }

    private static void showSamples() {
        var samples = LlmServingApplication.getSampleTasks();
        System.out.println("\n📋 Sample Tasks:");
        for (int i = 0; i < samples.size(); i++) {
            System.out.println("  " + (i + 1) + ". " + samples.get(i).get("name"));
            String preview = samples.get(i).get("task").replace('\n', ' ').trim();
            if (preview.length() > 100) preview = preview.substring(0, 100) + "...";
            System.out.println("     " + preview);
        }
        System.out.println("\n💡 Tip: Use /sample <n> to run a specific sample (e.g., /sample 1)");
    }

    // ========================================================================
    // Benchmarks
    // ========================================================================

    private static void runBenchmarks(Map<String, String> opts) {
        AppConfig cfg = AppConfig.getInstance();
        String backend = opts.getOrDefault("backend", "ollama");

        String baseUrl;
        String model;
        if ("vllm".equals(backend)) {
            baseUrl = cfg.getOpenaiApiBase();
            model = cfg.getModelName();
        } else {
            baseUrl = cfg.getOllamaUrl() + "/v1";
            model = cfg.getOllamaModel();
        }

        System.out.println("Backend: " + backend);
        System.out.println("Base URL: " + baseUrl);
        System.out.println("Model: " + model);

        BenchmarkRunner runner = new BenchmarkRunner(baseUrl, model);
        String scenario = opts.getOrDefault("bench-scenario", "all");
        int repeats = Integer.parseInt(opts.getOrDefault("bench-repeats", "5"));
        int maxTokens = Integer.parseInt(opts.getOrDefault("bench-max-tokens", "256"));
        double temp = Double.parseDouble(opts.getOrDefault("bench-temperature", "0.7"));

        List<String> scenarios = "all".equals(scenario)
                ? List.of("throughput", "kv-cache", "batching")
                : List.of(scenario);

        List<Map<String, Object>> results = new ArrayList<>();

        try {
            for (String s : scenarios) {
                System.out.println("\nRunning scenario: " + s + "...");
                switch (s) {
                    case "throughput" -> results.add(runner.runThroughput(repeats, maxTokens, temp));
                    case "kv-cache" -> results.add(runner.runKvCache(repeats, 1024, maxTokens, temp));
                    case "batching" -> {
                        String concStr = opts.getOrDefault("bench-concurrency", "1,2,4,8");
                        List<Integer> levels = Arrays.stream(concStr.split(","))
                                .map(String::trim).map(Integer::parseInt).toList();
                        results.add(runner.runBatching(levels, maxTokens, temp));
                    }
                }
            }

            // Print report
            System.out.println(BenchmarkRunner.formatReport(results));

            // Save if requested
            String outputPath = opts.get("output");
            if (outputPath != null) {
                Map<String, Object> payload = new LinkedHashMap<>();
                payload.put("backend", backend);
                payload.put("base_url", baseUrl);
                payload.put("model", model);
                payload.put("results", results);

                String json = mapper.writerWithDefaultPrettyPrinter().writeValueAsString(payload);
                Files.writeString(Path.of(outputPath), json);
                System.out.println("Results saved to: " + outputPath);
            }
        } catch (Exception e) {
            System.err.println("Benchmark failed: " + e.getMessage());
            System.err.println("Make sure the LLM server is running.");
            System.exit(1);
        }
    }
}
