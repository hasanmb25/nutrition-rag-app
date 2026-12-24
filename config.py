import json
import os
import urllib.error
import urllib.request

from dotenv import load_dotenv

load_dotenv()

SUPPORTED_PROVIDERS = ("openai", "gemini", "huggingface", "ollama")


def secret_from_env(*names):
    """First real value among the given variables. Blank values and the
    "your_..." placeholders copied from .env.example count as missing."""
    for name in names:
        value = (os.getenv(name) or "").strip()
        if value and not value.lower().startswith("your_"):
            return value
    return None


class Config:
    """Central configuration class to hold and validate environment variables."""

    AI_PROVIDER = os.getenv("AI_PROVIDER", "openai").strip().lower()
    REQUESTED_PROVIDER = AI_PROVIDER
    FALLBACK_REASON = None

    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/")
    FALLBACK_PROVIDER = os.getenv("FALLBACK_PROVIDER", "gemini").strip().lower()
    OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "").strip() or "gemma3:12b"

    OPENAI_API_KEY = secret_from_env("OPENAI_API_KEY")
    GOOGLE_API_KEY = secret_from_env("GOOGLE_API_KEY", "GEMINI_API_KEY")
    HF_TOKEN = secret_from_env("HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "HUGGINGFACE_API_KEY")

    MODELS = {
        "openai": {
            "vision": "gpt-4o-mini",
            "recipe": "gpt-4o-mini",
            "critique": "gpt-4o",
            "profile": "gpt-4o-mini",
            "embedding": "text-embedding-3-small",
        },
        "gemini": {
            "vision": "gemini-3.5-flash",
            "recipe": "gemini-3.5-flash",
            "critique": "gemini-3.5-flash",
            "profile": "gemini-3.5-flash",
            "embedding": "gemini-embedding-001",
        },
        "huggingface": {
            "vision": "Qwen/Qwen2.5-VL-7B-Instruct",
            "recipe": "meta-llama/Llama-3.1-8B-Instruct",
            "critique": "meta-llama/Llama-3.1-8B-Instruct",
            "profile": "meta-llama/Llama-3.1-8B-Instruct",
            "embedding": "BAAI/bge-small-en-v1.5",
        },
        "ollama": {
            "vision": OLLAMA_CHAT_MODEL,
            "recipe": OLLAMA_CHAT_MODEL,
            "critique": OLLAMA_CHAT_MODEL,
            "profile": OLLAMA_CHAT_MODEL,
            "embedding": "nomic-embed-text",
        },
    }

    MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
    MYSQL_USER = os.getenv("MYSQL_USER", "root")
    MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
    MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "nutrition_app")
    # Hosted MySQL (e.g. Aiven) uses its own port and requires TLS. MYSQL_SSL_CA
    # may be a path to the provider's CA certificate or the certificate text itself.
    MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306").strip() or 3306)
    MYSQL_SSL_CA = os.getenv("MYSQL_SSL_CA", "").strip() or None

    @classmethod
    def ollama_problem(cls, timeout=2.0):
        """Return why Ollama can't serve the configured models, or None if it can."""
        url = f"{cls.OLLAMA_BASE_URL}/api/tags"
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                payload = json.load(response)
        except (urllib.error.URLError, OSError, ValueError):
            return f"Ollama is not reachable at {cls.OLLAMA_BASE_URL}"
        installed = set()
        for model in payload.get("models", []):
            name = model.get("name", "")
            installed.add(name)
            if name.endswith(":latest"):
                installed.add(name[: -len(":latest")])
        missing = sorted(
            name for name in set(cls.MODELS["ollama"].values()) if name not in installed
        )
        if missing:
            return f"Ollama model(s) not downloaded: {', '.join(missing)}"
        return None

    @classmethod
    def resolve_provider(cls):
        """Switch from Ollama to FALLBACK_PROVIDER if Ollama can't be used."""
        cls.REQUESTED_PROVIDER = cls.AI_PROVIDER
        cls.FALLBACK_REASON = None
        if cls.AI_PROVIDER != "ollama":
            return
        problem = cls.ollama_problem()
        if problem is None:
            return
        if cls.FALLBACK_PROVIDER in ("", "none", "ollama"):
            raise ValueError(f"CRITICAL ERROR: {problem}, and no FALLBACK_PROVIDER is set.")
        print(f"WARNING: {problem}. Falling back to AI_PROVIDER={cls.FALLBACK_PROVIDER}.")
        cls.FALLBACK_REASON = problem
        cls.AI_PROVIDER = cls.FALLBACK_PROVIDER

    @classmethod
    def validate(cls):
        """Fail fast if critical environment variables are missing."""
        if cls.FALLBACK_REASON and cls.AI_PROVIDER not in SUPPORTED_PROVIDERS:
            raise ValueError(
                f"CRITICAL ERROR: {cls.FALLBACK_REASON}, and FALLBACK_PROVIDER "
                f"'{cls.AI_PROVIDER}' is not one of {SUPPORTED_PROVIDERS}."
            )
        if cls.AI_PROVIDER not in SUPPORTED_PROVIDERS:
            raise ValueError(
                f"CRITICAL ERROR: AI_PROVIDER must be one of {SUPPORTED_PROVIDERS}, "
                f"got '{cls.AI_PROVIDER}'."
            )
        if cls.AI_PROVIDER == "openai" and not cls.OPENAI_API_KEY:
            raise ValueError("CRITICAL ERROR: OPENAI_API_KEY is missing from the .env file.")
        if cls.AI_PROVIDER == "gemini" and not cls.GOOGLE_API_KEY:
            if cls.FALLBACK_REASON:
                raise ValueError(
                    f"CRITICAL ERROR: {cls.FALLBACK_REASON}, and the Gemini fallback "
                    "needs GOOGLE_API_KEY in the .env file."
                )
            raise ValueError("CRITICAL ERROR: GOOGLE_API_KEY is missing from the .env file.")
        if cls.AI_PROVIDER == "huggingface" and not cls.HF_TOKEN:
            raise ValueError("CRITICAL ERROR: HF_TOKEN is missing from the .env file.")
        if not cls.MYSQL_USER:
            raise ValueError("CRITICAL ERROR: MYSQL_USER is missing from the .env file.")


Config.resolve_provider()
Config.validate()
