from langchain_ollama import ChatOllama
from config_generator import load_config_as_dict
from logger import get_logger, Logger


logger: Logger = get_logger("LLM Model Initializer")


def llm_initializer():
    logger.info("(*) Initializing LLM Model...")
    llm_config = load_config_as_dict()['llm']
    llm_config['model'] = 'qwen3:8b'  # Didn't change the config.yaml file so changed here
    llm_model = ChatOllama(
        model=llm_config['model'],
        temperature=llm_config['temperature'],
        num_predict=llm_config['max_tokens'],  # Ollama's equivalent of Groq's max_tokens
        num_ctx=llm_config['num_ctx'],
        reasoning=llm_config['reasoning'],
        keep_alive=llm_config['keep_alive'],
    )
    logger.info("(*) LLM Model Initialized.")
