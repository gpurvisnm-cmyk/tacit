# Environment for the qwen3.5:9b arm

- Hardware: Apple M3, 16 GB unified memory (11.8 GiB available to Metal)
- Ollama: 0.40.18, native arm64 build
- Model: qwen3.5:9b, digest d63f830f28d515fefea546f213fca7a75e9dd5176ef51a6deabc952d1c99a911
- Server settings: OLLAMA_CONTEXT_LENGTH=32768 (the scaffold requests num_ctx=16384), thinking off
- Python 3.11.3, torch 2.15.0 (CPU); full pins in requirements.lock
- macOS 27.0
