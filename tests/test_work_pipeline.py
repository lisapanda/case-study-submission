"""Regression coverage for the migrated extraction and persistence contracts."""

import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from langchain_core.messages import AIMessage

from resume_platform.dashboard import load_workspace, render
from resume_platform.enrich import enrich, merged_months, month_index
from resume_platform.export import export_contents
from resume_platform.extract import extract
from resume_platform.llm import load_cached, parse_one
from resume_platform.pipeline import run
from resume_platform.schema import ResumeExtraction


def extraction_record():
    return ResumeExtraction.model_validate({
        "full_name": "Example Analyst", "preferred_name": None, "name_prefix": None, "post_nominals": [],
        "contact": {"email": "analyst@example.com", "phone": None, "linkedin": None},
        "base_locations": [{"city": "New York", "country": "United States", "basis": "stated"}],
        "summary": "Investment analyst with technology coverage.", "stated_years_experience": None,
        "experiences": [{"employer": "Example Capital", "title": "Analyst", "location": "New York",
            "country": "United States", "start": "2020-01", "end": "present", "dates_raw": "Jan 2020 - Present",
            "duration_months": None, "employment_type": "full_time", "role_function": "buy_side_investing",
            "employer_type": "hedge_fund", "investment_approach": "fundamental", "sectors": ["Technology"],
            "asset_classes": ["Public Equities"], "coverage_regions": ["US"], "highlights": ["Researched technology companies."]}],
        "education": [], "certifications": [], "cfa_status": "none", "languages": [],
        "programming_languages": ["Python"], "data_tools": [], "other_skills": [], "activities": [],
        "primary_approach": "fundamental", "primary_sectors": ["Technology"], "agency": None,
        "sensitive_data_present": [], "inconsistencies": [],
    })


def write_docx(path, text="Example Analyst"):
    xml = ('<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
           '<w:body><w:p><w:r><w:t>' + text + '</w:t></w:r></w:p>'
           '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Technology</w:t></w:r></w:p></w:tc></w:tr></w:tbl>'
           '<w:p><w:r><w:txbxContent><w:p><w:r><w:t>Text box evidence</w:t></w:r></w:p>'
           '</w:txbxContent></w:r></w:p></w:body></w:document>')
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", xml)


class WorkPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw, self.out, self.cache = [self.root / name for name in ("raw", "out", "cache")]
        self.raw.mkdir()
        self.source = self.raw / "analyst.docx"
        write_docx(self.source)
        self.today = date(2025, 1, 15)

    def run_pipeline(self, **kwargs):
        return run(self.raw, self.out, self.cache, today=self.today, log=lambda _: None, **kwargs)

    @staticmethod
    def parsed(*args, **kwargs):
        return extraction_record(), {"input_tokens": 100, "output_tokens": 50, "estimated": False}, 0.1, "test:model"

    def test_docx_tables_textboxes_and_content_hash(self):
        doc = extract(self.source, self.today)
        self.assertIsNone(doc.error)
        self.assertIn("Technology", doc.text)
        self.assertIn("Text box evidence", doc.text)
        self.assertEqual(doc.diagnostics["textboxes"], 1)
        self.assertEqual(doc.diagnostics["table_rows_with_text"], 1)
        self.assertEqual(len(doc.sha256), 64)

    def test_invalid_document_is_reported(self):
        self.source.write_bytes(b"not a document")
        result = self.run_pipeline()
        self.assertEqual(result["candidates"], [])
        self.assertIn("analyst.docx", result["meta"]["failures"])
        self.assertEqual(result["issues"][0]["title"], "File not parsed")

    def test_offline_missing_cache_never_calls_model(self):
        with patch("resume_platform.llm.get_model") as factory:
            result = self.run_pipeline()
        factory.assert_not_called()
        self.assertEqual(len(result["meta"]["failures"]), 1)

    def test_success_cache_skip_and_failed_refresh_preserves_profile(self):
        with patch("resume_platform.llm.parse_one", side_effect=self.parsed) as parser:
            first = self.run_pipeline(mode="api")
            second = self.run_pipeline(mode="api")
        self.assertEqual(parser.call_count, 1)
        self.assertEqual(len(first["candidates"]), 1)
        self.assertEqual(second["meta"]["files_unchanged"], 1)
        self.assertEqual(first["candidates"][0]["total_years"], 5.1)
        doc = extract(self.source, self.today)
        self.assertIsNotNone(load_cached(self.cache, doc.sha256))
        with patch("resume_platform.llm.parse_one", side_effect=RuntimeError("Provider unavailable")):
            failed = self.run_pipeline(mode="api", refresh=True)
        self.assertEqual(failed["candidates"][0]["id"], first["candidates"][0]["id"])
        self.assertIn("Provider unavailable", failed["meta"]["failures"]["analyst.docx"])
        self.assertEqual(len(load_workspace(self.out)["candidates"]), 1)
        with patch("resume_platform.llm.parse_one", side_effect=self.parsed) as retry:
            recovered = self.run_pipeline(mode="api")
        retry.assert_called_once()
        self.assertEqual(recovered["meta"]["failures"], {})

    def test_partial_batch_keeps_successful_file(self):
        (self.raw / "broken.pdf").write_bytes(b"broken PDF")
        with patch("resume_platform.llm.parse_one", side_effect=self.parsed):
            result = self.run_pipeline(mode="api")
        self.assertEqual(len(result["candidates"]), 1)
        self.assertIn("broken.pdf", result["meta"]["failures"])

    def test_missing_source_does_not_delete_saved_profile(self):
        with patch("resume_platform.llm.parse_one", side_effect=self.parsed):
            self.run_pipeline(mode="api")
        self.source.unlink()
        result = self.run_pipeline()
        self.assertEqual(len(result["candidates"]), 1)

    def test_cached_extraction_can_rebuild_output_offline(self):
        with patch("resume_platform.llm.parse_one", side_effect=self.parsed):
            self.run_pipeline(mode="api")
        self.out.joinpath("candidates.json").unlink()
        with patch("resume_platform.llm.get_model") as factory:
            rebuilt = self.run_pipeline()
        factory.assert_not_called()
        self.assertEqual(len(rebuilt["candidates"]), 1)

    def test_evaluation_reports_follow_custom_output_and_can_be_disabled(self):
        with patch("resume_platform.llm.parse_one", side_effect=self.parsed):
            result = self.run_pipeline(mode="api")
        self.assertEqual(result["meta"]["evaluation"]["status"], "complete")
        self.assertEqual(result["meta"]["evaluation"]["resumes"], 1)
        report = json.loads((self.out / "eval" / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(report["evaluated_files"][0]["file"], self.source.name)
        with patch("resume_platform.evaluate.run") as evaluator:
            disabled = self.run_pipeline(run_evaluation=False)
        evaluator.assert_not_called()
        self.assertEqual(disabled["meta"]["evaluation"]["status"], "disabled")

    def test_evaluation_failure_preserves_successful_parse(self):
        with patch("resume_platform.llm.parse_one", side_effect=self.parsed), \
                patch("resume_platform.evaluate.run", side_effect=OSError("Report folder unavailable")):
            result = self.run_pipeline(mode="api")
        self.assertEqual(len(load_workspace(self.out)["candidates"]), 1)
        self.assertEqual(result["meta"]["failures"], {})
        self.assertEqual(result["meta"]["evaluation"],
                         {"status": "failed", "error": "Report folder unavailable"})

    def test_invalid_llm_json_is_not_accepted(self):
        doc = extract(self.source, self.today)
        with patch("resume_platform.llm.get_model") as factory:
            factory.return_value.invoke.return_value = AIMessage(content='{"full_name":"Missing required facts"}')
            with self.assertRaises(ValueError):
                parse_one(doc, self.source, model="test", provider="openai")

    def test_llm_response_is_validated_and_usage_recorded(self):
        doc = extract(self.source, self.today)
        with patch("resume_platform.llm.get_model") as factory:
            factory.return_value.invoke.return_value = AIMessage(content=extraction_record().model_dump_json(),
                usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
                response_metadata={"model_name": "actual-model"})
            result, usage, _, actual = parse_one(doc, self.source, model="test", provider="openai")
        self.assertEqual(result.full_name, "Example Analyst")
        self.assertEqual(usage["output_tokens"], 50)
        self.assertEqual(actual, "openai:actual-model")

    def test_experience_uses_resume_date_and_counts_overlaps_once(self):
        x = extraction_record().model_dump()
        x["experiences"].append({**x["experiences"][0], "start": "2021-01", "end": "2022-01"})
        x["experiences"].append({**x["experiences"][0], "start": "2017-01", "end": "2019-12", "employment_type": "internship"})
        doc = extract(self.source, self.today)
        result = enrich({"sha256": doc.sha256, "extraction": x, "model": "test", "produced_by": "test"},
                        doc.to_dict(), date(2026, 11, 28))
        self.assertEqual(result["total_years"], 5.1)
        self.assertEqual(result["as_of"], "2025-01-15")
        self.assertEqual(merged_months([(month_index(2020, 1), month_index(2020, 12)),
                                        (month_index(2020, 6), month_index(2021, 2))]), 14)

    def test_downloads_omit_source_text_escape_formula_and_html(self):
        with patch("resume_platform.llm.parse_one", side_effect=self.parsed):
            result = self.run_pipeline(mode="api")
        candidate = result["candidates"][0]
        candidate["display_name"] = "=HYPERLINK(unsafe)"
        candidate["summary"] = "</script><script>alert(1)</script>"
        exports = export_contents(result["candidates"], result["issues"], result["meta"])
        self.assertIn("'=HYPERLINK", exports["candidates.csv"])
        self.assertNotIn("search_text", json.loads(exports["candidates.json"])["candidates"][0])
        html = render(**result)
        self.assertNotIn("</script><script>alert(1)</script>", html)
        self.assertIn("\\u003c/script>", html)

    def test_invalid_mode_and_worker_count_fail_before_writes(self):
        for kwargs in ({"mode": "invalid"}, {"workers": 0}, {"workers": 9}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.run_pipeline(**kwargs)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
