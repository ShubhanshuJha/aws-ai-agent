from .base_llm import BaseLLM


class GeneralChatLLM(BaseLLM):
    """Plain conversational Q&A, no tools -- larger model, reasoning enabled."""

    profile_name = "general_chat"
    description = "General conversation without tools"
    default_system_prompt = (
        "You are a helpful assistant. Answer clearly and concisely, and say so "
        "when you are unsure rather than guessing."
    )
