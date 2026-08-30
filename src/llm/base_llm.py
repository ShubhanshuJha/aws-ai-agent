from langchain_ollama import ChatOllama

from config_generator import get_llm_profile
from logger import get_logger, Logger


logger: Logger = get_logger("Base LLM")


class BaseLLM:
    """Common wiring for every LLM profile defined in the config file.

    A subclass only has to declare which profile it maps to; everything else
    (reading the profile, building the backend client, invoking it) is shared.
    The client is built lazily on first use, so creating the object is cheap
    and does not touch the Ollama server.
    """

    profile_name = None          # must match a key under llm.profiles in the config
    description = ""             # what this profile is meant for
    default_system_prompt = None  # optional, prepended when invoke() gets a plain string

    def __init__(self, config_path=None, **overrides):
        if not self.profile_name:
            raise NotImplementedError(
                f"{type(self).__name__} must set a 'profile_name' matching a config profile"
            )
        self.settings = get_llm_profile(self.profile_name, path=config_path)
        self.settings.update(overrides)  # per-instance tweaks without editing the YAML
        self.backend = self.settings.get("backend", "ollama")
        self._model = None

    @property
    def model(self):
        """The underlying LangChain chat model, built on first access."""
        if self._model is None:
            self._model = self._build_model()
        return self._model

    def _build_model(self):
        if self.backend != "ollama":
            raise NotImplementedError(
                f"Backend '{self.backend}' is not supported yet (profile: {self.profile_name})"
            )
        logger.info("(*) Initializing '%s' profile -> %s ...", self.profile_name, self.settings["model"])
        model = ChatOllama(
            model=self.settings["model"],
            temperature=self.settings.get("temperature", 0.0),
            num_predict=self.settings.get("max_tokens"),  # Ollama's equivalent of Groq's max_tokens
            num_ctx=self.settings.get("num_ctx"),
            reasoning=self.settings.get("reasoning", False),
            keep_alive=self.settings.get("keep_alive", -1),
        )
        logger.info("(*) LLM Model Initialized: %s", self.profile_name)
        return model

    def _as_messages(self, prompt):
        """Accept a plain string or a ready-made message list."""
        if not isinstance(prompt, str):
            return prompt
        if self.default_system_prompt:
            return [("system", self.default_system_prompt), ("human", prompt)]
        return [("human", prompt)]

    def invoke(self, prompt, **kwargs):
        """Run the model once and return the AIMessage."""
        return self.model.invoke(self._as_messages(prompt), **kwargs)

    def stream(self, prompt, **kwargs):
        """Yield response chunks as they arrive."""
        return self.model.stream(self._as_messages(prompt), **kwargs)

    def bind_tools(self, tools, **kwargs):
        """Return a tool-bound version of the model (for agent / tool-calling use)."""
        return self.model.bind_tools(tools, **kwargs)

    def __repr__(self):
        return (
            f"<{type(self).__name__} profile={self.profile_name} "
            f"model={self.settings.get('model')} temperature={self.settings.get('temperature')}>"
        )
