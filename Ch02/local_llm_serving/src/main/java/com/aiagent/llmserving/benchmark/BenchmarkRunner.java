package com.aiagent.llmserving.benchmark;

import com.fasterxml.jackson.databind.ObjectMapper;
import okhttp3.*;
import okhttp3.sse.EventSource;
import okhttp3.sse.EventSourceListener;
import okhttp3.sse.EventSources;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.time.Duration;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Performance benchmark for local LLM serving — mirrors Python benchmark.py.
 *
 * Three scenarios:
 *   1. throughput  — single-stream decode TPS + TTFT
 *   2. kv-cache    — prefix cache hit vs. miss TTFT comparison
 *   3. batching    — aggregate throughput at varying concurrency
 */
public class BenchmarkRunner {

    private static final Logger log = LoggerFactory.getLogger(BenchmarkRunner.class);
    private static final ObjectMapper mapper = new ObjectMapper();
    private static final MediaType JSON = MediaType.parse("application/json");

    private final OkHttpClient httpClient;
    private final String baseUrl;
    private final String model;

    public BenchmarkRunner(String baseUrl, String model) {
        this.baseUrl = baseUrl;
        this.model = model;
        this.httpClient = new OkHttpClient.Builder()
                .connectTimeout(30, TimeUnit.SECONDS)
                .readTimeout(120, TimeUnit.SECONDS)
                .build();
    }

    // ========================================================================
    // Scenario 1: Throughput + TTFT
    // ========================================================================

    public Map<String, Object> runThroughput(int repeats, int maxTokens, double temperature) {
        List<Map<String, Object>> messages = List.of(
                Map.of("role", "system", "content", "You are a helpful assistant."),
                Map.of("role", "user", "content",
                        "Write a detailed explanation of how KV Cache works in transformer inference.")
        );

        List<StreamMetrics> runs = new ArrayList<>();
        for (int i = 0; i < repeats; i++) {
            StreamMetrics m = streamOnce(messages, maxTokens, temperature);
            runs.add(m);
            log.info("throughput run {}/{}: TTFT={:.3f}s, decode={:.1f} tok/s, output={} tok",
                    i + 1, repeats, m.ttft, m.decodeTps, (int) m.outputTokens);
        }

        double ttftMean = runs.stream().mapToDouble(r -> r.ttft).average().orElse(0);
        double tpsMean = runs.stream().mapToDouble(r -> r.decodeTps).average().orElse(0);
        double tokMean = runs.stream().mapToDouble(r -> r.outputTokens).average().orElse(0);

        Map<String, Object> result = new LinkedHashMap<>();
        result.put("scenario", "throughput");
        result.put("repeats", repeats);
        result.put("ttft_mean_s", round(ttftMean, 3));
        result.put("decode_tps_mean", round(tpsMean, 1));
        result.put("output_tokens_mean", round(tokMean, 0));
        return result;
    }

    // ========================================================================
    // Scenario 2: KV Cache hit vs miss
    // ========================================================================

    public Map<String, Object> runKvCache(int repeats, int prefixTokens, int maxTokens, double temperature) {
        String basePrompt = buildPaddedSystemPrompt(prefixTokens);
        List<Map<String, Object>> warmMessages = List.of(
                Map.of("role", "system", "content", basePrompt),
                Map.of("role", "user", "content", "In one short sentence, say hello.")
        );

        // Warm-up (cold start, not counted)
        streamOnce(warmMessages, maxTokens, temperature);

        List<Double> hitTtfts = new ArrayList<>();
        List<Double> missTtfts = new ArrayList<>();

        for (int i = 0; i < repeats; i++) {
            // Hit: identical prefix
            StreamMetrics hit = streamOnce(warmMessages, maxTokens, temperature);
            hitTtfts.add(hit.ttft);

            // Miss: mutated prefix
            String mutated = "[req-" + i + "-" + System.nanoTime() + "] " + basePrompt;
            List<Map<String, Object>> missMessages = List.of(
                    Map.of("role", "system", "content", mutated),
                    Map.of("role", "user", "content", "In one short sentence, say hello.")
            );
            StreamMetrics miss = streamOnce(missMessages, maxTokens, temperature);
            missTtfts.add(miss.ttft);

            log.info("kv-cache run {}/{}: hit TTFT={:.3f}s, miss TTFT={:.3f}s",
                    i + 1, repeats, hit.ttft, miss.ttft);
        }

        double hitMean = hitTtfts.stream().mapToDouble(d -> d).average().orElse(0);
        double missMean = missTtfts.stream().mapToDouble(d -> d).average().orElse(0);

        Map<String, Object> result = new LinkedHashMap<>();
        result.put("scenario", "kv-cache");
        result.put("prefix_tokens_approx", prefixTokens);
        result.put("repeats", repeats);
        result.put("ttft_hit_mean_s", round(hitMean, 3));
        result.put("ttft_miss_mean_s", round(missMean, 3));
        result.put("speedup", hitMean > 0 ? round(missMean / hitMean, 2) : null);
        return result;
    }

    // ========================================================================
    // Scenario 3: Batching (concurrent requests)
    // ========================================================================

    public Map<String, Object> runBatching(List<Integer> concurrencyLevels, int maxTokens, double temperature) {
        List<Map<String, Object>> messages = List.of(
                Map.of("role", "system", "content", "You are a helpful assistant."),
                Map.of("role", "user", "content", "Explain what a large language model is.")
        );

        List<Map<String, Object>> rows = new ArrayList<>();
        for (int level : concurrencyLevels) {
            long start = System.nanoTime();

            ExecutorService executor = Executors.newFixedThreadPool(level);
            List<Future<StreamMetrics>> futures = new ArrayList<>();
            for (int i = 0; i < level; i++) {
                futures.add(executor.submit(() -> streamOnce(messages, maxTokens, temperature)));
            }

            List<StreamMetrics> results = new ArrayList<>();
            for (Future<StreamMetrics> f : futures) {
                try {
                    results.add(f.get());
                } catch (Exception e) {
                    log.error("Batch request failed", e);
                }
            }
            executor.shutdown();

            double wall = (System.nanoTime() - start) / 1_000_000_000.0;
            double totalTokens = results.stream().mapToDouble(r -> r.outputTokens).sum();
            double aggTps = wall > 0 ? totalTokens / wall : 0;
            double perReqTps = level > 0 ? aggTps / level : 0;
            double ttftMean = results.stream().mapToDouble(r -> r.ttft).average().orElse(0);

            Map<String, Object> row = new LinkedHashMap<>();
            row.put("concurrency", level);
            row.put("wall_s", round(wall, 2));
            row.put("total_output_tokens", totalTokens);
            row.put("aggregate_tps", round(aggTps, 1));
            row.put("per_request_tps", round(perReqTps, 1));
            row.put("ttft_mean_s", round(ttftMean, 3));
            rows.add(row);

            log.info("batching concurrency={}: aggregate={:.1f} tok/s, per-request={:.1f} tok/s, wall={:.2f}s",
                    level, aggTps, perReqTps, wall);
        }

        Map<String, Object> result = new LinkedHashMap<>();
        result.put("scenario", "batching");
        result.put("levels", rows);
        return result;
    }

    // ========================================================================
    // Helpers
    // ========================================================================

    private static final String FILLER =
            "You are a meticulous assistant that follows the operating manual precisely. ";

    private String buildPaddedSystemPrompt(int targetTokens) {
        String header = "# Operating Manual\n"
                + "You are a helpful local assistant deployed for the AI Agent book experiment.\n\n";
        int approxChars = Math.max(0, targetTokens * 4 - header.length());
        int repeats = approxChars / FILLER.length() + 1;
        return header + FILLER.repeat(repeats);
    }

    record StreamMetrics(double ttft, double total, double outputTokens, double decodeTps) {}

    private StreamMetrics streamOnce(List<Map<String, Object>> messages, int maxTokens, double temperature) {
        long start = System.nanoTime();
        AtomicReference<Double> ttftRef = new AtomicReference<>(null);
        AtomicInteger chunkCount = new AtomicInteger(0);
        AtomicInteger usageTokens = new AtomicInteger(0);
        CountDownLatch latch = new CountDownLatch(1);
        AtomicReference<Throwable> errorRef = new AtomicReference<>();

        try {
            Map<String, Object> body = new LinkedHashMap<>();
            body.put("model", model);
            body.put("messages", messages);
            body.put("max_tokens", maxTokens);
            body.put("temperature", temperature);
            body.put("stream", true);
            body.put("stream_options", Map.of("include_usage", true));

            String json = mapper.writeValueAsString(body);
            Request req = new Request.Builder()
                    .url(baseUrl + "/chat/completions")
                    .post(RequestBody.create(json, JSON))
                    .header("Authorization", "Bearer EMPTY")
                    .build();

            EventSource.Factory factory = EventSources.createFactory(httpClient);
            factory.newEventSource(req, new EventSourceListener() {
                @Override
                public void onEvent(EventSource es, String id, String type, String data) {
                    if ("[DONE]".equals(data.trim())) {
                        latch.countDown();
                        return;
                    }
                    try {
                        @SuppressWarnings("unchecked")
                        Map<String, Object> chunk = mapper.readValue(data, Map.class);
                        if (chunk.containsKey("usage")) {
                            Map<String, Object> usage = (Map<String, Object>) chunk.get("usage");
                            if (usage != null && usage.get("completion_tokens") != null) {
                                usageTokens.set(((Number) usage.get("completion_tokens")).intValue());
                            }
                        }
                        List<Map<String, Object>> choices = (List<Map<String, Object>>) chunk.get("choices");
                        if (choices != null && !choices.isEmpty()) {
                            Map<String, Object> delta = (Map<String, Object>) choices.get(0).get("delta");
                            if (delta != null && delta.get("content") != null) {
                                if (ttftRef.get() == null) {
                                    ttftRef.set((System.nanoTime() - start) / 1_000_000_000.0);
                                }
                                chunkCount.incrementAndGet();
                            }
                        }
                    } catch (Exception ignored) {}
                }

                @Override
                public void onClosed(EventSource es) { latch.countDown(); }

                @Override
                public void onFailure(EventSource es, Throwable t, okhttp3.Response r) {
                    errorRef.set(t != null ? t : new IOException("SSE failed: " + r));
                    latch.countDown();
                }
            });

            latch.await(120, TimeUnit.SECONDS);

        } catch (Exception e) {
            errorRef.set(e);
        }

        double total = (System.nanoTime() - start) / 1_000_000_000.0;
        double ttft = ttftRef.get() != null ? ttftRef.get() : total;
        double tokens = usageTokens.get() > 0 ? usageTokens.get() : chunkCount.get();
        double decodeTime = Math.max(total - ttft, 1e-6);
        double decodeTps = tokens > 0 ? tokens / decodeTime : 0;

        return new StreamMetrics(ttft, total, tokens, decodeTps);
    }

    // ========================================================================
    // Report
    // ========================================================================

    public static String formatReport(List<Map<String, Object>> results) {
        StringBuilder sb = new StringBuilder();
        sb.append("\n").append("=" .repeat(68)).append("\n");
        sb.append("Local LLM Serving Benchmark Results\n");
        sb.append("=" .repeat(68)).append("\n");

        for (Map<String, Object> r : results) {
            String scenario = (String) r.get("scenario");
            switch (scenario) {
                case "throughput" -> {
                    sb.append("\n[throughput] Single-stream throughput / TTFT\n");
                    sb.append(String.format("  Runs           : %s%n", r.get("repeats")));
                    sb.append(String.format("  Avg TTFT       : %.3f s%n", r.get("ttft_mean_s")));
                    sb.append(String.format("  Avg decode TPS : %.1f tok/s%n", r.get("decode_tps_mean")));
                    sb.append(String.format("  Avg output len : %.0f tok%n", r.get("output_tokens_mean")));
                }
                case "kv-cache" -> {
                    sb.append("\n[kv-cache] Prefix cache hit vs miss (TTFT)\n");
                    sb.append(String.format("  Prefix length  : ~%s tok%n", r.get("prefix_tokens_approx")));
                    sb.append(String.format("  Hit avg TTFT   : %.3f s%n", r.get("ttft_hit_mean_s")));
                    sb.append(String.format("  Miss avg TTFT  : %.3f s%n", r.get("ttft_miss_mean_s")));
                    if (r.get("speedup") != null) {
                        sb.append(String.format("  Cache speedup  : %.2fx%n", r.get("speedup")));
                    }
                }
                case "batching" -> {
                    sb.append("\n[batching] Concurrency vs. aggregate throughput\n");
                    sb.append(String.format("  %4s | %10s | %12s | %11s | %8s%n",
                            "Conc", "Agg tok/s", "Per-req tok/s", "Avg TTFT(s)", "Wall(s)"));
                    sb.append(String.format("  %s%n", "-".repeat(58)));
                    @SuppressWarnings("unchecked")
                    List<Map<String, Object>> levels = (List<Map<String, Object>>) r.get("levels");
                    if (levels != null) {
                        for (Map<String, Object> row : levels) {
                            sb.append(String.format("  %4s | %10.1f | %12.1f | %11.3f | %8.2f%n",
                                    row.get("concurrency"), row.get("aggregate_tps"),
                                    row.get("per_request_tps"), row.get("ttft_mean_s"),
                                    row.get("wall_s")));
                        }
                    }
                }
            }
        }
        sb.append("\n").append("=" .repeat(68)).append("\n");
        return sb.toString();
    }

    private static double round(double val, int decimals) {
        double factor = Math.pow(10, decimals);
        return Math.round(val * factor) / factor;
    }
}
