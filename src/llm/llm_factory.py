from config_generator import get_section, list_llm_profiles
from logger import get_logger, Logger

from .agent_llm import AgentLLM
from .coding_llm import CodingLLM
from .fast_lightweight_llm import FastLightweightLLM
from .general_chat_llm import GeneralChatLLM
from .rectifier_llm import RectifierLLM


logger: Logger = get_logger("LLM Factory")

# Config profile name -> the class that owns it.
LLM_REGISTRY = {
    AgentLLM.profile_name: AgentLLM,
    GeneralChatLLM.profile_name: GeneralChatLLM,
    CodingLLM.profile_name: CodingLLM,
    FastLightweightLLM.profile_name: FastLightweightLLM,
    RectifierLLM.profile_name: RectifierLLM,
}

_instances = {}


def get_llm(profile=None, config_path=None, **overrides):
    """Return the LLM wrapper for a profile, defaulting to llm.default_profile.

    Instances are cached per profile so the same object (and the same resident
    Ollama model) is reused across the app. Passing overrides bypasses the
    cache, since those settings are specific to that caller.
    """
    name = profile if profile else get_section("llm", path=config_path).get("default_profile")
    if name not in LLM_REGISTRY:
        raise KeyError(f"Unknown LLM profile '{name}'. Available: {', '.join(LLM_REGISTRY)}")

    if overrides:
        return LLM_REGISTRY[name](config_path=config_path, **overrides)

    if name not in _instances:
        _instances[name] = LLM_REGISTRY[name](config_path=config_path)
    else:
        logger.info("(*) Reusing already initialized profile: %s", name)
    return _instances[name]


def available_profiles():
    """Profiles that have both a config entry and a class -- what get_llm() accepts."""
    return sorted(set(LLM_REGISTRY) & set(list_llm_profiles()))


def check_registry(config_path=None):
    """Warn about config profiles with no class, and classes with no config entry."""
    configured = set(list_llm_profiles(path=config_path))
    registered = set(LLM_REGISTRY)

    for name in sorted(configured - registered):
        logger.warning("Profile '%s' is in the config but has no class in LLM_REGISTRY", name)
    for name in sorted(registered - configured):
        logger.warning("Class for profile '%s' has no matching entry under llm.profiles", name)

    return sorted(configured & registered)
