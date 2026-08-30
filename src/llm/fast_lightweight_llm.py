from .base_llm import BaseLLM


class FastLightweightLLM(BaseLLM):
    """Cheap/fast fallback -- short answers and classification-style tasks."""

    profile_name = "fast_lightweight"
    description = "Fast, short-answer and classification tasks"
