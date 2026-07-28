# Local LLM Serving (Java Edition)

Java implementation of the **local LLM serving service** from
[ai-agent-book](https://github.com/bojieli/ai-agent-book) Chapter 2.

Automatically selects the best inference backend — **vLLM** (NVIDIA GPU) or
**Ollama** (Mac / CPU) — and provides tool calling with ReAct loop,
streaming responses, and performance benchmarks.

## Quick Start

### Prerequisites

- **Java 17+**
- **Maven 3.8+**
- Either **vLLM** (NVIDIA GPU + Python) or **Ollama** (all platforms)

### Build

```bash
cd local_llm_serving
mvn clean package -DskipTests
```

### Run (Interactive Mode)

```bash
java -jar target/local-llm-serving-1.0.0.jar
```

The app auto-detects vLLM (if NVIDIA GPU is available) or falls back to Ollama.

### Force a Specific Backend

```bash
# Use Ollama explicitly
java -jar target/local-llm-serving-1.0.0.jar --backend ollama

# Use vLLM explicitly
java -jar target/local-llm-serving-1.0.0.jar --backend vllm
```

## Usage

### Interactive Mode (default)

```bash
java -jar target/local-llm-serving-1.0.0.jar --mode interactive
```

Commands:
- `/reset` — Reset conversation
- `/tools` — Show available tools
- `/samples` — Show sample tasks
- `/sample <n>` — Run sample task number n
- `/stream` — Toggle streaming
- `/exit` — Exit

### Single Task Mode

```bash
java -jar target/local-llm-serving-1.0.0.jar --mode single --task "What's the weather in Tokyo?"
```

### System Info

```bash
java -jar target/local-llm-serving-1.0.0.jar --info
```

### Compatibility Check

```bash
java -jar target/local-llm-serving-1.0.0.jar --compat
```

### Benchmarking

```bash
# Run all benchmarks (Ollama)
java -jar target/local-llm-serving-1.0.0.jar --benchmark --backend ollama

# Run specific scenario
java -jar target/local-llm-serving-1.0.0.jar --benchmark \
    --bench-scenario kv-cache --backend ollama

# Save results
java -jar target/local-llm-serving-1.0.0.jar --benchmark \
    --output results.json
```

## Project Structure

```
src/main/java/com/aiagent/llmserving/
├── LlmServingApplication.java    # Main app: backend detection, ReAct loop
├── config/
│   └── AppConfig.java            # Configuration (mirrors Python config.py)
├── model/
│   ├── Message.java              # OpenAI-compatible message model
│   ├── ToolDefinition.java       # Tool/function definition schema
│   └── StreamChunk.java          # Streaming chunk DTO
├── tools/
│   ├── ToolRegistry.java         # Tool registry + implementations
│   └── ToolResult.java           # Tool execution result
├── agent/
│   ├── AgentBackend.java         # Common agent interface
│   ├── VllmAgent.java            # vLLM backend (OpenAI-compatible API)
│   └── OllamaAgent.java          # Ollama backend (native + OpenAI-compatible)
├── server/
│   └── VllmServerLauncher.java   # vLLM process manager
├── benchmark/
│   └── BenchmarkRunner.java      # Throughput / KV-cache / Batching benchmarks
└── cli/
    ├── MainCli.java              # CLI entry point (interactive + single mode)
    └── CompatibilityCheck.java   # System compatibility checker
```

## Built-in Tools

| Tool | Description |
|------|-------------|
| `get_current_temperature` | Real-time weather via Open-Meteo API |
| `get_current_time` | Current time in any IANA timezone |
| `convert_currency` | Currency conversion with simulated rates |
| `code_interpreter` | Mathematical expression evaluator |

## Setup: Ollama

```bash
# Install Ollama
# macOS:  brew install ollama
# Linux:  curl -fsSL https://ollama.com/install.sh | sh
# Windows: https://ollama.com/download/windows

# Start the server
ollama serve

# Pull the model
ollama pull qwen3:0.6b
```

## Setup: vLLM

```bash
pip install vllm

# Start vLLM server manually
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3-0.6B \
    --enable-auto-tool-choice \
    --tool-call-parser hermes

# Or use the Java launcher (requires Python on PATH)
# The app will auto-start vLLM if not running
```

## Configuration

Edit `src/main/resources/application.properties` or set system properties:

```
model.name=Qwen/Qwen3-0.6B
vllm.host=localhost
vllm.port=8000
ollama.host=localhost
ollama.port=11434
ollama.model=qwen3:0.6b
```

## Related

- Original Python project: https://github.com/bojieli/ai-agent-book/tree/main/chapter2/local_llm_serving
- Book homepage: https://github.com/bojieli/ai-agent-book
