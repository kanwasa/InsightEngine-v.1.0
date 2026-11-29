from dataclasses import dataclass


@dataclass(frozen=True)
class LLMConfig:
    model: str = "qwen3.5:4b"
    host: str = "http://localhost:11434"
    temperature: float = 0.0
    timeout: float = 180.0
    context_window: int = 8192
    max_output_tokens: int = 2048
    max_context_chars: int = 16000