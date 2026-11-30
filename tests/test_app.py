"""Exercise the real Streamlit entry point against an isolated resume library."""

import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from resume_platform.dashboard import load_workspace
from test_work_pipeline import extraction_record, write_docx

APP = Path(__file__).resolve().parents[1] / "app.py"


class WorkspaceUITests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.raw, self.out, self.cache = [root / name for name in ("raw", "out", "cache")]
        self.raw.mkdir()
        write_docx(self.raw / "example.docx")
        environment = patch.dict(os.environ, {
            "LLM_PROVIDER": "openrouter", "LLM_MODEL": "gemini-4-argon",
            "OPENROUTER_API_KEY": "server-key", "LLM_STRONG_MODEL": "", "LLM_STRONG_PROVIDER": "",
            "LLM_API_KEY": "", "LLM_BASE_URL": "", "OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": "",
            "GOOGLE_API_KEY": "",
        })
        environment.start()
        self.addCleanup(environment.stop)
        dotenv = patch("resume_platform.models.load_dotenv")
        dotenv.start()
        self.addCleanup(dotenv.stop)
        for name, value in (("RAW_DIR", self.raw), ("PROCESSED_DIR", self.out), ("LLM_CACHE_DIR", self.cache)):
            patcher = patch(f"resume_platform.config.{name}", value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_loading_is_read_only_then_api_parse_refreshes_dashboard(self):
        result = (extraction_record(), {"input_tokens": 10, "output_tokens": 20, "estimated": False}, 0.1, "test:model")
        with patch("resume_platform.llm.parse_one", return_value=result) as parser:
            app = AppTest.from_file(str(APP), default_timeout=30).run()
            self.assertFalse(app.exception)
            parser.assert_not_called()
            self.assertFalse(self.out.exists())
            self.assertEqual([tab.label for tab in app.tabs],
                             ["Candidate dashboard", "Instructions", "Resume library", "Planned improvements"])
            app.button(key="extract_batch").click().run()
            self.assertFalse(app.exception)
            parser.assert_called_once()
            self.assertEqual(len(load_workspace(self.out)["candidates"]), 1)
            self.assertEqual(app.session_state["parse_report"]["files_updated"], 1)
            self.assertEqual(app.session_state["parse_report"]["evaluation"]["resumes"], 1)
            app.run()
            parser.assert_called_once()

    def test_evaluation_is_hidden_and_future_work_explains_ground_truth_and_monitoring(self):
        with patch("resume_platform.llm.get_model") as factory, \
                patch("resume_platform.evaluate.run") as evaluator:
            app = AppTest.from_file(str(APP), default_timeout=30).run()
        self.assertFalse(app.exception)
        factory.assert_not_called()
        evaluator.assert_not_called()
        self.assertFalse(self.out.exists())
        self.assertNotIn("evaluate_workspace", [button.key for button in app.button])
        future = "\n".join(item.value for item in app.tabs[3].markdown)
        self.assertIn("human-generated ground truth", future)
        self.assertIn("Production monitoring", future)

    def test_instructions_load_current_defaults_and_only_trimmed_providers(self):
        with patch.dict(os.environ, {"LLM_PROVIDER": "", "LLM_MODEL": ""}):
            app = AppTest.from_file(str(APP), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="primary_provider").options,
                         ["OpenRouter", "Anthropic", "OpenAI", "Google Gemini"])
        self.assertEqual(app.selectbox(key="primary_provider").value, "openrouter")
        self.assertEqual(app.text_input(key="primary_model_openrouter").value, "gemini-4-argon")
        self.assertEqual(app.text_input(key="primary_api_key_openrouter").value, "")
        instructions = "\n".join(item.value for item in app.tabs[1].markdown)
        for phrase in ("Browse prepared profiles", "Offline", "20 MB", "Add resumes to library",
                       "Re-parse all source resumes"):
            self.assertIn(phrase, instructions)

    def test_session_settings_reach_client_without_environment_or_saved_credentials(self):
        environment = dict(os.environ)
        with patch("resume_platform.models.init_chat_model") as factory:
            factory.return_value.invoke.return_value = AIMessage(content=extraction_record().model_dump_json())
            app = AppTest.from_file(str(APP), default_timeout=30).run()
            app.selectbox(key="primary_provider").set_value("openai").run()
            app.text_input(key="primary_model_openai").set_value("session-model")
            app.text_input(key="primary_api_key_openai").set_value("session-only-key").run()
            factory.assert_not_called()
            app.button(key="extract_batch").click().run()
        self.assertFalse(app.exception)
        factory.assert_called_once_with("session-model", model_provider="openai", api_key="session-only-key",
                                        timeout=60, max_retries=2)
        self.assertEqual(dict(os.environ), environment)
        snapshot = load_workspace(self.out)
        self.assertEqual(snapshot["meta"]["provider"], "openai")
        self.assertEqual(snapshot["meta"]["model"], "session-model")
        self.assertNotIn("session-only-key", json.dumps(snapshot))
        for path in self.root_files():
            self.assertNotIn(b"session-only-key", path.read_bytes(), path.name)
        another = AppTest.from_file(str(APP), default_timeout=30).run()
        self.assertEqual(another.selectbox(key="primary_provider").value, "openrouter")
        self.assertEqual(another.text_input(key="primary_api_key_openrouter").value, "")

    def root_files(self):
        return (path for path in Path(self.temp.name).rglob("*") if path.is_file())

    def test_switching_providers_keeps_separate_model_and_key_drafts(self):
        app = AppTest.from_file(str(APP), default_timeout=30).run()
        app.text_input(key="primary_model_openrouter").set_value("vendor/session-model")
        app.text_input(key="primary_api_key_openrouter").set_value("router-session-key").run()
        app.selectbox(key="primary_provider").set_value("openai").run()
        self.assertEqual(app.text_input(key="primary_model_openai").value, "")
        self.assertEqual(app.text_input(key="primary_api_key_openai").value, "")
        self.assertTrue(app.button(key="extract_batch").disabled)
        app.text_input(key="primary_model_openai").set_value("other-model").run()
        app.selectbox(key="primary_provider").set_value("openrouter").run()
        self.assertEqual(app.text_input(key="primary_model_openrouter").value, "vendor/session-model")
        self.assertEqual(app.text_input(key="primary_api_key_openrouter").value, "router-session-key")

    def test_stronger_model_uses_its_selected_provider_and_key(self):
        with patch("resume_platform.models.init_chat_model") as factory:
            factory.return_value.invoke.return_value = AIMessage(content=extraction_record().model_dump_json())
            app = AppTest.from_file(str(APP), default_timeout=30).run()
            app.text_input(key="primary_api_key_openrouter").set_value("primary-session-key").run()
            app.checkbox(key="configure_strong").check().run()
            app.selectbox(key="strong_provider").set_value("google_genai").run()
            app.text_input(key="strong_model_google_genai").set_value("strong-session-model")
            app.text_input(key="strong_api_key_google_genai").set_value("strong-session-key").run()
            app.checkbox(key="parse_strong").check().run()
            app.button(key="extract_batch").click().run()
        self.assertFalse(app.exception)
        factory.assert_called_once_with("strong-session-model", model_provider="google_genai",
                                        api_key="strong-session-key", timeout=120, max_retries=2)
        app.checkbox(key="configure_strong").uncheck().run()
        self.assertFalse(app.checkbox(key="parse_strong").value)
        self.assertTrue(app.checkbox(key="parse_strong").disabled)

    def test_blank_key_uses_environment_fallback(self):
        with patch("resume_platform.models.init_chat_model") as factory:
            factory.return_value.invoke.return_value = AIMessage(content=extraction_record().model_dump_json())
            app = AppTest.from_file(str(APP), default_timeout=30).run()
            app.button(key="extract_batch").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(factory.call_args.kwargs["api_key"], "server-key")
        self.assertEqual(factory.call_args.kwargs["base_url"], "https://openrouter.ai/api/v1")

    def test_missing_model_blocks_api_but_does_not_block_offline_mode(self):
        with patch("resume_platform.llm.get_model") as factory:
            app = AppTest.from_file(str(APP), default_timeout=30).run()
            app.text_input(key="primary_model_openrouter").set_value(" ").run()
            self.assertTrue(app.button(key="extract_batch").disabled)
            app.radio(key="parse_mode").set_value("Offline · cached only").run()
            self.assertFalse(app.button(key="extract_batch").disabled)
            app.button(key="extract_batch").click().run()
        self.assertFalse(app.exception)
        factory.assert_not_called()

    def test_session_key_is_redacted_from_failures_and_saved_reports(self):
        with patch("resume_platform.llm.get_model", side_effect=ValueError("Rejected session-secret-key")):
            app = AppTest.from_file(str(APP), default_timeout=30).run()
            app.text_input(key="primary_api_key_openrouter").set_value("session-secret-key").run()
            app.button(key="extract_batch").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("[redacted]" in message.value for message in app.error))
        for path in self.root_files():
            self.assertNotIn(b"session-secret-key", path.read_bytes(), path.name)

    def test_offline_mode_reports_uncached_file_without_model(self):
        with patch("resume_platform.llm.get_model") as factory:
            app = AppTest.from_file(str(APP), default_timeout=30).run()
            app.radio(key="parse_mode").set_value("Offline · cached only").run()
            app.button(key="extract_batch").click().run()
            self.assertFalse(app.exception)
            factory.assert_not_called()
            self.assertTrue(any("No cached extraction" in message.value for message in app.error))

    def test_upload_sanitizes_names_deduplicates_and_keeps_versions(self):
        spec = importlib.util.spec_from_file_location("workspace_app", APP)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        first, created = module._store_upload("../../sample.pdf", b"first document")
        self.assertTrue(created)
        self.assertEqual(first.parent, self.raw)
        duplicate, created = module._store_upload("different-name.pdf", b"first document")
        self.assertFalse(created)
        self.assertEqual(duplicate, first)
        second, created = module._store_upload("sample.pdf", b"changed document")
        self.assertTrue(created)
        self.assertNotEqual(first, second)
        self.assertEqual(first.read_bytes(), b"first document")
        for name, data in (("bad.exe", b"text"), ("empty.pdf", b"")):
            with self.assertRaises(ValueError):
                module._store_upload(name, data)


if __name__ == "__main__":
    unittest.main()
