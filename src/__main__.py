"""Smoke check for the package: `python -m llm` from the src/ directory.

Lists the profiles the config and the registry agree on, and shows what each
one resolves to without contacting the Ollama server.
"""

from logger import get_logger, Logger

from llm.llm_factory import available_profiles, check_registry, get_llm


logger: Logger = get_logger("LLM Package")


def main():
    logger.info("Registered profiles: %s", available_profiles())
    check_registry()
    for profile_name in available_profiles():
        logger.info("%s -> %r", profile_name, get_llm(profile_name))
    logger.info("Default: %r", get_llm())


if __name__ == "__main__":
    main()
