from .base_llm import BaseLLM


class AgentLLM(BaseLLM):
    """Tool-calling model used by create_agent -- low temperature, no thinking step."""

    profile_name = "agent"
    description = "Tool-calling / agent reasoning"
