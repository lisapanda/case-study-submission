"""Lazy LangChain model factories, adapted from lca-deepagents/python/models.py.

Select providers in the project .env or process environment. Importing this
module does not create clients or require credentials. Explicit arguments take
precedence over environment settings; process settings take precedence over .env.
"""

import argparse
import os
from typing import Any

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel

from resume_platform.config import PROJECT_ROOT


DEFAULT_PROVIDER = "openrouter"
DEFAULT_MODEL = "gemini-4-argon"


# Alias -> (LangChain provider, dependency extra, credential variable).
_PROVIDERS = {
    "anthropic": ("anthropic", "anthropic", "ANTHROPIC_API_KEY"),
    "openai": ("openai", "openai", "OPENAI_API_KEY"),
    "azure_openai": ("azure_openai", "azure", "AZURE_OPENAI_API_KEY"),
    "google_genai": ("google_genai", "google", "GOOGLE_API_KEY"),
    "google_vertexai": ("google_vertexai", "vertex", None),
    "bedrock_converse": ("bedrock_converse", "bedrock", None),
    "groq": ("groq", "groq", "GROQ_API_KEY"),
    "ollama": ("ollama", "ollama", None),
    "kimi": ("openai", "openai", "KIMI_API_KEY"),
    "openrouter": ("openai", "openai", "OPENROUTER_API_KEY"),
}
_BASE_URLS = {
    "kimi": "https://api.moonshot.cn/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}


def _resolve_model(
    model: str | None = None,
    provider: str | None = None,
    *,
    strong: bool = False,
) -> tuple[str, str]:
    """Resolve the provider alias and model ID using the shared precedence rules."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    configured_model = os.getenv("LLM_MODEL", "").strip()
    strong_model = os.getenv("LLM_STRONG_MODEL", "").strip() if strong else ""
    model_name = (model or strong_model or configured_model or DEFAULT_MODEL).strip()
    prefix, separator, remainder = model_name.partition(":")
    # Only known aliases consume a prefix; other colons remain part of a model ID.
    prefixed_provider = prefix.lower() if separator and prefix.lower() in _PROVIDERS else None
    if prefixed_provider:
        if provider and provider.strip().lower() != prefixed_provider:
            raise ValueError("Model prefix and explicit provider must agree.")
        model_name = remainder.strip()
    selected = (
        provider
        or prefixed_provider
        or (os.getenv("LLM_STRONG_PROVIDER") if strong_model else None)
        or os.getenv("LLM_PROVIDER")
        or DEFAULT_PROVIDER
    ).strip().lower()
    if selected not in _PROVIDERS:
        raise ValueError(f"Unsupported LLM provider {selected!r}. Choose: {', '.join(_PROVIDERS)}")
    if not model_name:
        raise ValueError("LLM model name must not be empty.")
    # A provider change needs its own model ID; never send OpenRouter's default ID
    # to another provider when configuration is incomplete.
    if model is None and not strong_model and not configured_model and selected != DEFAULT_PROVIDER:
        raise ValueError(f"Set LLM_MODEL when selecting a provider other than {DEFAULT_PROVIDER}.")

    return selected, model_name


def get_model(
    model: str | None = None,
    provider: str | None = None,
    *,
    strong: bool = False,
    **kwargs: Any,
) -> BaseChatModel:
    """Create a model from settings, or override it per call.

    Both ``get_model('openai:gpt-4.1-mini')`` and
    ``get_model('gpt-4.1-mini', provider='openai')`` are supported.
    Extra keyword arguments go to the selected provider's LangChain integration.
    Strong models fall back to the normal selection unless configured separately.
    """
    selected, model_name = _resolve_model(model, provider, strong=strong)

    langchain_provider, extra, key_variable = _PROVIDERS[selected]
    options: dict[str, Any] = {}
    if key_variable:
        # The provider's credential takes priority over the generic override.
        api_key = os.getenv(key_variable) or os.getenv("LLM_API_KEY")
        if api_key:
            options["api_key"] = api_key
    if selected in _BASE_URLS:
        options["base_url"] = _BASE_URLS[selected]
    if selected in {"openai", "kimi", "openrouter", "ollama"}:
        if base_url := os.getenv("LLM_BASE_URL"):
            options["base_url"] = base_url
    if selected == "azure_openai":
        if deployment := os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"):
            options["azure_deployment"] = deployment
    if selected == "bedrock_converse":
        if region := os.getenv("AWS_REGION_NAME") or os.getenv("AWS_DEFAULT_REGION"):
            options["region_name"] = region
    if langchain_provider in {"anthropic", "openai", "azure_openai", "groq", "google_genai"}:
        options.update(timeout=120 if strong else 60, max_retries=2)
    # Per-call options intentionally override the provider defaults above.
    options.update(kwargs)
    try:
        return init_chat_model(model_name, model_provider=langchain_provider, **options)
    except ImportError as exc:
        raise ImportError(
            f"Install the {selected} integration with: "
            f'uv pip install --python .venv/Scripts/python.exe -e ".[{extra}]"'
        ) from exc


def get_strong_model(**kwargs: Any) -> BaseChatModel:
    """Create the separately configured stronger model, or the normal fallback."""
    return get_model(strong=True, **kwargs)


def main(argv: list[str] | None = None) -> None:
    """Call the model with ``--prompt 'Your question'`` or ``--interactive``."""
    parser = argparse.ArgumentParser(description="Test the configured language model.")
    parser.add_argument(
        "prompt", nargs="?",
        help="Prompt to send (defaults to a short connectivity check).",
    )
    parser.add_argument("--prompt", dest="test_prompt", help="Test sentence to send to the model.")
    parser.add_argument(
        "-i", "--interactive", action="store_true",
        help="Type a question in the terminal, call the model, and print its answer.",
    )
    parser.add_argument("--model", help="Model ID, optionally prefixed with provider:.")
    parser.add_argument("--provider", help="Override the configured provider.")
    parser.add_argument("--strong", action="store_true", help="Use the stronger model configuration.")
    args = parser.parse_args(argv)
    if args.prompt is not None and args.test_prompt is not None:
        parser.error("Supply either a positional prompt or --prompt, not both.")
    prompt = args.test_prompt if args.test_prompt is not None else args.prompt
    if args.interactive:
        if prompt is not None:
            parser.error("Use --interactive without a positional prompt or --prompt.")
        try:
            prompt = input("Your question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nModel call cancelled.")
            return
        if not prompt:
            parser.error("Enter a non-empty question.")
    if prompt is None:
        prompt = "Reply with exactly: Model call successful."

    provider, model_name = _resolve_model(args.model, args.provider, strong=args.strong)
    # This CLI is a real connectivity request; normal module imports stay lazy.
    model = get_model(model_name, provider=provider, strong=args.strong)
    response = model.invoke(prompt)
    print("Model call successful.")
    print(f"Provider: {provider}")
    print(f"Model: {model_name}")
    reported_model = response.response_metadata.get("model_name") or response.response_metadata.get("model")
    if reported_model and reported_model != model_name:
        print(f"Response model: {reported_model}")
    print("Response:")
    print(response.text)


if __name__ == "__main__":
    main()
