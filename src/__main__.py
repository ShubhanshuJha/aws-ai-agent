"""Smoke check for the package: `python -m llm` from the src/ directory.

Lists the profiles the config and the registry agree on, and shows what each
one resolves to without contacting the Ollama server.
"""

from logger import get_logger, Logger

from llm.llm_factory import available_profiles, check_registry, get_llm


logger: Logger = get_logger("AWS AI Agent")

llm_models: dict = {}

def main():
    global llm_models
    logger.info("Registered profiles: %s", available_profiles())
    check_registry()
    for profile_name in available_profiles():
        llm_models[profile_name.lower()] = get_llm(profile_name)
        logger.info("%s -> %r", profile_name, llm_models[profile_name.lower()])
    llm_models['default'] = get_llm()
    logger.info("Default: %r", llm_models['default'])


if __name__ == "__main__":
    main()
