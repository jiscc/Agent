package com.aiagent.llmserving.server;

import com.aiagent.llmserving.config.AppConfig;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.*;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;

/**
 * Manages the vLLM server process — mirrors Python server.py.
 *
 * Starts vLLM as a subprocess with the configured arguments,
 * waits for the /health endpoint, and provides start/stop/restart.
 */
public class VllmServerLauncher {

    private static final Logger log = LoggerFactory.getLogger(VllmServerLauncher.class);

    private final AppConfig config;
    private Process process;
    private final String serverUrl;

    public VllmServerLauncher() {
        this.config = AppConfig.getInstance();
        this.serverUrl = config.getVllmUrl();
    }

    /**
     * Build the vLLM command-line arguments list.
     */
    public List<String> buildCommand() {
        List<String> cmd = new ArrayList<>();
        cmd.add("python");
        cmd.add("-m");
        cmd.add("vllm.entrypoints.openai.api_server");
        cmd.add("--model");
        cmd.add(config.getModelName());
        cmd.add("--port");
        cmd.add(String.valueOf(config.getVllmPort()));
        cmd.add("--host");
        cmd.add(config.getVllmHost());

        if (config.isEnableAutoToolChoice()) {
            cmd.add("--enable-auto-tool-choice");
        }
        if (config.getToolCallParser() != null && !config.getToolCallParser().isBlank()) {
            cmd.add("--tool-call-parser");
            cmd.add(config.getToolCallParser());
        }
        if (config.getChatTemplate() != null && !config.getChatTemplate().isBlank()) {
            cmd.add("--chat-template");
            cmd.add(config.getChatTemplate());
        }
        cmd.add("--max-model-len");
        cmd.add(String.valueOf(config.getMaxModelLen()));
        cmd.add("--gpu-memory-utilization");
        cmd.add(String.valueOf(config.getGpuMemoryUtilization()));
        cmd.add("--dtype");
        cmd.add(config.getDtype());
        if (config.isEnforceEager()) {
            cmd.add("--enforce-eager");
        }

        return cmd;
    }

    /**
     * Start the vLLM server and optionally wait for it to be ready.
     */
    public void start(boolean waitForReady, int timeoutSeconds) throws IOException {
        if (isRunning()) {
            log.info("vLLM server is already running");
            return;
        }

        // Ensure logs directory
        File logDir = new File("logs");
        logDir.mkdirs();

        List<String> cmd = buildCommand();
        log.info("Starting vLLM server: {}", String.join(" ", cmd));

        ProcessBuilder pb = new ProcessBuilder(cmd);
        pb.redirectErrorStream(true);

        File logFile = new File(logDir, "vllm_server.log");
        pb.redirectOutput(ProcessBuilder.Redirect.appendTo(logFile));

        process = pb.start();
        log.info("vLLM server process started with PID: {}", process.pid());
        log.info("Server logs: {}", logFile.getAbsolutePath());

        if (waitForReady) {
            waitForReady(timeoutSeconds);
        }
    }

    public void start(boolean waitForReady) throws IOException {
        start(waitForReady, 120);
    }

    public void start() throws IOException {
        start(true, 120);
    }

    /**
     * Poll the /health endpoint until the server responds 200.
     */
    private void waitForReady(int timeoutSeconds) {
        long deadline = System.currentTimeMillis() + timeoutSeconds * 1000L;
        HttpClient client = HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(2))
                .build();

        log.info("Waiting for vLLM server at {}/health ...", serverUrl);

        while (System.currentTimeMillis() < deadline) {
            // Check if process died
            if (process != null && !process.isAlive()) {
                throw new RuntimeException("vLLM server process died with exit code: " + process.exitValue());
            }

            try {
                HttpRequest req = HttpRequest.newBuilder()
                        .uri(URI.create(serverUrl + "/health"))
                        .timeout(Duration.ofSeconds(2))
                        .GET()
                        .build();
                HttpResponse<String> resp = client.send(req, HttpResponse.BodyHandlers.ofString());
                if (resp.statusCode() == 200) {
                    log.info("vLLM server is ready!");

                    // Check models
                    HttpRequest modelReq = HttpRequest.newBuilder()
                            .uri(URI.create(serverUrl + "/v1/models"))
                            .GET().build();
                    HttpResponse<String> modelResp = client.send(modelReq, HttpResponse.BodyHandlers.ofString());
                    if (modelResp.statusCode() == 200) {
                        log.info("Available models: {}", modelResp.body());
                    }
                    return;
                }
            } catch (Exception e) {
                // Server not ready yet
            }

            try {
                Thread.sleep(2000);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new RuntimeException("Interrupted while waiting for server");
            }
        }
        throw new RuntimeException("vLLM server did not start within " + timeoutSeconds + " seconds");
    }

    /**
     * Stop the vLLM server gracefully.
     */
    public void stop() {
        if (process != null && process.isAlive()) {
            log.info("Stopping vLLM server...");
            process.destroy();
            try {
                process.waitFor(10, java.util.concurrent.TimeUnit.SECONDS);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
            if (process.isAlive()) {
                log.warn("Server did not stop gracefully, force killing...");
                process.destroyForcibly();
            }
            process = null;
            log.info("vLLM server stopped");
        }
    }

    /**
     * Check if the server is responding.
     */
    public boolean isRunning() {
        if (process != null && !process.isAlive()) {
            return false;
        }
        try {
            HttpClient client = HttpClient.newBuilder()
                    .connectTimeout(Duration.ofSeconds(2))
                    .build();
            HttpRequest req = HttpRequest.newBuilder()
                    .uri(URI.create(serverUrl + "/health"))
                    .timeout(Duration.ofSeconds(2))
                    .GET().build();
            HttpResponse<String> resp = client.send(req, HttpResponse.BodyHandlers.ofString());
            return resp.statusCode() == 200;
        } catch (Exception e) {
            return false;
        }
    }

    public void restart() throws IOException, InterruptedException {
        log.info("Restarting vLLM server...");
        stop();
        Thread.sleep(2000);
        start(true);
    }

    public String getServerUrl() {
        return serverUrl;
    }
}
