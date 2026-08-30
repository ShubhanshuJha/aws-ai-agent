import os

import yaml

from logger import get_logger

log = get_logger(__name__)


DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config",
    "model_config.yaml",
)
CONFIG_PATH = os.path.abspath(os.getenv("CONFIG_PATH", DEFAULT_CONFIG_PATH))

_config_cache = {}


def load_config_as_dict(path=None, reload=False):
    """Read the YAML config file and return it as a dict.

    The parsed file is cached per path so repeated calls don't hit the disk
    again; pass reload=True to force a fresh read after editing the YAML.
    """
    config_path = os.path.abspath(path) if path else CONFIG_PATH

    if not reload and config_path in _config_cache:
        return _config_cache[config_path]

    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if config is None:
        config = {}
        log.warning("Config file is empty: %s", config_path)
    elif not isinstance(config, dict):
        raise ValueError(
            f"Config file must contain a YAML mapping, got {type(config).__name__}: {config_path}"
        )

    _config_cache[config_path] = config
    log.info("Loaded config from %s (sections: %s)", config_path, ", ".join(config) or "none")
    return config


def get_section(section, path=None):
    """Return one top-level section, e.g. get_section('rag')."""
    config = load_config_as_dict(path=path)
    if section not in config:
        raise KeyError(f"Section '{section}' missing from config: {path if path else CONFIG_PATH}")
    return config[section]


def get_value(dotted_key, default=None, path=None):
    """Look up a nested value by dotted path, e.g. get_value('rag.retrieval.top_k').

    Returns `default` if any part of the path is missing.
    """
    node = load_config_as_dict(path=path)
    for key in dotted_key.split("."):
        if not isinstance(node, dict) or key not in node:
            log.warning("Config key '%s' not found, using default: %r", dotted_key, default)
            return default
        node = node[key]
    return node


def list_llm_profiles(path=None):
    """Names of every profile defined under llm.profiles."""
    return list(get_section("llm", path=path).get("profiles", {}))


def get_llm_profile(profile=None, path=None):
    """Return one LLM profile as a dict, defaulting to llm.default_profile.

    The returned dict carries the profile name under 'profile' so callers can
    log which one they ended up with.
    """
    llm_config = get_section("llm", path=path)
    profiles = llm_config.get("profiles") or {}
    if not profiles:
        raise KeyError("No profiles defined under 'llm.profiles' in the config file")

    name = profile if profile else llm_config.get("default_profile")
    if not name:
        raise KeyError("No profile requested and 'llm.default_profile' is not set")
    if name not in profiles:
        raise KeyError(f"Unknown LLM profile '{name}'. Available: {', '.join(profiles)}")

    settings = dict(profiles[name])
    settings["profile"] = name
    log.info("Using LLM profile '%s' (model: %s)", name, settings.get("model"))
    return settings


if __name__ == "__main__":
    log.info("Config path: %s", CONFIG_PATH)
    log.info("Sections: %s", list(load_config_as_dict()))
    log.info("LLM profiles: %s", list_llm_profiles())
    log.info("Default profile: %s", get_llm_profile())
    log.info("Enabled tools: %s", get_value("tools.enabled", default=[]))
    log.info("Retrieval top_k: %s", get_value("rag.retrieval.top_k", default=5))
