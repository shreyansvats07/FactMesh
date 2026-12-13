import os
from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel

load_dotenv()

def get_llm(temperature: float = 0.0) -> BaseChatModel:
    """Return the configured ChatModel (gemini or opeai)"""
    provider = os.getenv("LLM_PROVIDER","google").lower()

    # if provider == "openai":
    #     from langchain_openai import ChatOpenAI
    #     model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    #     return ChatOpenAI(model=model, temperature=temperature)

    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        model = os.getenv("GOOGLE_MODEL", "gemini-2.5-flash")
        return ChatGoogleGenerativeAI(model=model, temperature=temperature)

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")
    