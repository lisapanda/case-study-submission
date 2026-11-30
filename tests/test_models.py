"""Provider configuration checks; no credentials or network calls required."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dotenv import load_dotenv

from resume_platform.models import get_model, get_strong_model


class ModelConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.dotenv = patch("resume_platform.models.load_dotenv")
        self.dotenv.start()
        self.addCleanup(self.dotenv.stop)
        self.factory_patch = patch("resume_platform.models.init_chat_model")
        self.factory = self.factory_patch.start()
        self.addCleanup(self.factory_patch.stop)

    def test_default_and_strong_fallback(self):
        get_strong_model()
        self.factory.assert_called_once_with(
            "gemini-4-argon", model_provider="openai", base_url="https://openrouter.ai/api/v1",
            timeout=120, max_retries=2
        )

    def test_every_provider_routes_to_langchain(self):
        for provider in (
            "anthropic", "openai", "azure_openai", "google_genai", "google_vertexai",
            "bedrock_converse", "groq", "ollama", "kimi", "openrouter",
        ):
            with self.subTest(provider=provider):
                get_model("custom-model", provider=provider)
                expected = "openai" if provider in {"kimi", "openrouter"} else provider
                self.assertEqual(self.factory.call_args.kwargs["model_provider"], expected)

    def test_prefixed_override_preserves_ollama_tag(self):
        os.environ.update(LLM_PROVIDER="anthropic", LLM_MODEL="claude-haiku-4-5")
        get_model("ollama:qwen3.5:2b")
        self.factory.assert_called_once_with("qwen3.5:2b", model_provider="ollama")

    def test_separate_strong_provider(self):
        os.environ.update(
            LLM_PROVIDER="openai", LLM_MODEL="gpt-4.1-mini",
            LLM_STRONG_MODEL="anthropic:claude-sonnet-4-6",
        )
        get_strong_model()
        self.assertEqual(self.factory.call_args.args[0], "claude-sonnet-4-6")
        self.assertEqual(self.factory.call_args.kwargs["model_provider"], "anthropic")

    def test_compatible_endpoint_and_explicit_key_precedence(self):
        os.environ.update(OPENROUTER_API_KEY="provider-key", LLM_API_KEY="fallback-key")
        get_model("openrouter:vendor/model", api_key="explicit-key")
        options = self.factory.call_args.kwargs
        self.assertEqual(options["base_url"], "https://openrouter.ai/api/v1")
        self.assertEqual(options["api_key"], "explicit-key")
        get_model("openrouter:vendor/model")
        self.assertEqual(self.factory.call_args.kwargs["api_key"], "provider-key")

    def test_cloud_configuration(self):
        os.environ.update(AZURE_OPENAI_DEPLOYMENT_NAME="resume-deployment", AWS_REGION_NAME="us-east-1")
        get_model("azure_openai:deployment")
        self.assertEqual(self.factory.call_args.kwargs["azure_deployment"], "resume-deployment")
        get_model("bedrock_converse:anthropic.model-id")
        self.assertEqual(self.factory.call_args.kwargs["region_name"], "us-east-1")

    def test_invalid_configuration_fails_before_client_creation(self):
        for model, provider in (("openai:", None), ("model", "unknown"), ("openai:model", "anthropic")):
            with self.subTest(model=model, provider=provider), self.assertRaises(ValueError):
                get_model(model, provider)
        os.environ["LLM_PROVIDER"] = "ollama"
        with self.assertRaisesRegex(ValueError, "Set LLM_MODEL"):
            get_model()
        self.factory.assert_not_called()

    def test_missing_integration_has_install_hint(self):
        self.factory.side_effect = ImportError("missing integration")
        with self.assertRaisesRegex(ImportError, r'\.\[groq\]'):
            get_model("groq:custom-model")

    def test_project_dotenv_preserves_process_configuration(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".env").write_text(
                "LLM_MODEL=anthropic:claude-haiku-4-5\nANTHROPIC_API_KEY=local-key\n",
                encoding="utf-8",
            )
            os.environ["LLM_MODEL"] = "openai:gpt-4.1-mini"
            with patch("resume_platform.models.PROJECT_ROOT", root), patch(
                "resume_platform.models.load_dotenv", side_effect=load_dotenv
            ):
                get_model()
            self.assertEqual(self.factory.call_args.args[0], "gpt-4.1-mini")
            self.assertEqual(self.factory.call_args.kwargs["model_provider"], "openai")
            self.assertNotIn("api_key", self.factory.call_args.kwargs)


if __name__ == "__main__":
    unittest.main()
