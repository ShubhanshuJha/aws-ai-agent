from .base_llm import BaseLLM


class CodingLLM(BaseLLM):
    """Code generation and review -- bigger context window for multi-file work."""

    profile_name = "coding"
    description = "Code generation and review"
    default_system_prompt = (
        "You are a precise coding assistant. Return working code that matches the "
        "conventions of the surrounding project, and keep explanations short."
    )
