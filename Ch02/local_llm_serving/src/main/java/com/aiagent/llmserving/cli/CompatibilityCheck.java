package com.aiagent.llmserving.cli;

import java.util.Map;

/**
 * System compatibility checker — mirrors Python check_compatibility.py.
 * Detects OS, CUDA availability, and recommends the best backend.
 */
public class CompatibilityCheck {

    private final boolean cudaAvailable;
    private final String osName;
    private final String osArch;
    private final String javaVersion;

    public CompatibilityCheck() {
        this.osName = System.getProperty("os.name");
        this.osArch = System.getProperty("os.arch");
        this.javaVersion = System.getProperty("java.version");
        this.cudaAvailable = detectCuda();
    }

    private boolean detectCuda() {
        // Check for CUDA via nvidia-smi
        try {
            ProcessBuilder pb = new ProcessBuilder("nvidia-smi",
                    "--query-gpu=name,memory.total", "--format=csv,noheader");
            pb.redirectErrorStream(true);
            Process p = pb.start();
            String output = new String(p.getInputStream().readAllBytes()).trim();
            int exitCode = p.waitFor();
            if (exitCode == 0 && !output.isEmpty()) {
                System.out.println("  ✅ NVIDIA GPU found: " + output);
                return true;
            }
        } catch (Exception e) {
            // nvidia-smi not found
        }
        System.out.println("  ❌ No NVIDIA GPU detected (nvidia-smi not found)");
        return false;
    }

    public void printSystemInfo() {
        System.out.println("=" .repeat(60));
        System.out.println("🔍 System Compatibility Check");
        System.out.println("=" .repeat(60));

        System.out.println("\n📊 System Information:");
        System.out.println("  OS: " + osName + " (" + osArch + ")");
        System.out.println("  Java: " + javaVersion);

        System.out.println("\n🎮 GPU Check:");
        // CUDA detection already printed during construction
    }

    public void printRecommendations() {
        System.out.println("\n" + "=" .repeat(60));
        System.out.println("💡 Recommendations");
        System.out.println("=" .repeat(60));

        boolean isMac = osName.toLowerCase().contains("mac");
        boolean isWindows = osName.toLowerCase().contains("win");

        if (cudaAvailable) {
            System.out.println("\n✅ Your system supports vLLM!");
            System.out.println("\nNext steps:");
            System.out.println("1. Build: mvn clean package");
            System.out.println("2. Run: java -jar target/local-llm-serving-1.0.0.jar");
            System.out.println("3. The app will automatically use vLLM backend");
        } else if (isMac) {
            System.out.println("\n🍎 You're on macOS — will use Ollama");
            printOllamaSetup();
        } else if (isWindows) {
            System.out.println("\n🪟 You're on Windows without CUDA — will use Ollama");
            printOllamaSetup();
        } else {
            System.out.println("\n🐧 You're on Linux without CUDA — will use Ollama");
            printOllamaSetup();
        }

        System.out.println("\n" + "=" .repeat(60));
        System.out.println("For more details, see the README at:");
        System.out.println("https://github.com/bojieli/ai-agent-book/tree/main/chapter2/local_llm_serving");
        System.out.println("=" .repeat(60));
    }

    private void printOllamaSetup() {
        System.out.println("\n📋 Setup steps:\n");
        System.out.println("1️⃣  Install Ollama:");
        System.out.println("   https://ollama.com/download");
        System.out.println("   Then run: ollama serve\n");
        System.out.println("2️⃣  Install a model:");
        System.out.println("   ollama pull qwen3:0.6b\n");
        System.out.println("3️⃣  Run the app:");
        System.out.println("   java -jar target/local-llm-serving-1.0.0.jar --backend ollama");
    }

    public boolean isCudaAvailable() { return cudaAvailable; }
    public String getOsName() { return osName; }
}
