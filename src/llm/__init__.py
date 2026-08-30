"""LLM wrappers -- one class per profile defined under llm.profiles in the config.

Typical use:
    from llm import get_llm

    answer = get_llm().invoke("What is a VPC?")          # llm.default_profile
    fixed = get_llm("rectifier").rectify(question, answer.content)
"""

from .agent_llm import AgentLLM
from .base_llm import BaseLLM
from .coding_llm import CodingLLM
from .fast_lightweight_llm import FastLightweightLLM
from .general_chat_llm import GeneralChatLLM
from .llm_factory import LLM_REGISTRY, available_profiles, check_registry, get_llm
from .rectifier_llm import RectifierLLM

__all__ = [
    "BaseLLM",
    "AgentLLM",
    "GeneralChatLLM",
    "CodingLLM",
    "FastLightweightLLM",
    "RectifierLLM",
    "LLM_REGISTRY",
    "get_llm",
    "available_profiles",
    "check_registry",
]
