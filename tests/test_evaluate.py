"""Offline regression coverage for evaluator reports and answer-key semantics."""

import csv
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from resume_platform import evaluate
from resume_platform.enrich import enrich
from resume_platform.extract import extract
from resume_platform.llm import save_cached
from test_work_pipeline import extraction_record, write_docx


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw = self.root / "raw"
        self.cache = self.root / "cache"
        self.out = self.root / "reports" / "evaluation"
        self.gold = self.root / "gold"
        self.compare = self.root / "comparison"
        self.today = date(2025, 1, 15)
        self.raw.mkdir()
        self.source = self.raw / "analyst.docx"
        write_docx(self.source)
        self.doc = extract(self.source, self.today)

    def save_record(self, record=None, *, doc=None, directory=None):
        return save_cached(
            directory or self.cache, doc or self.doc,
            extraction_record() if record is None else record,
            model="test:model", produced_by="synthetic regression fixture",
        )

    def run_evaluation(self, **kwargs):
        options = {"gold_dir": None, "today": self.today, "log": lambda _: None}
        options.update(kwargs)
        return evaluate.run(self.raw, self.cache, self.out, **options)

    def read_report(self, name):
        with (self.out / name).open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            return reader.fieldnames, rows

    def test_matching_cache_is_evaluated_without_model_calls_or_cache_changes(self):
        self.save_record()
        cache_file = self.cache / f"{self.doc.sha256}.json"
        original = cache_file.read_bytes()
        with patch("resume_platform.llm.get_model", side_effect=AssertionError("Offline evaluation called a model")) as factory:
            result = self.run_evaluation()
        factory.assert_not_called()
        self.assertEqual(cache_file.read_bytes(), original)
        self.assertEqual(result["summary"]["resumes"], 1)
        self.assertEqual(result["summary"]["skipped"], [])
        self.assertEqual(result["summary"]["evaluated_files"],
                         [{"file": self.doc.file, "sha256": self.doc.sha256}])
        # The fixture omits the claimed email: a parsed cache is not an accuracy pass.
        self.assertTrue(any(row["check"] == "grounding" and row["field"] == "contact.email"
                            for row in result["findings"]))
        self.assertEqual(json.loads((self.out / "findings.json").read_text(encoding="utf-8")),
                         result["findings"])

    def test_missing_and_corrupt_caches_are_reported_as_skipped(self):
        other_source = self.raw / "corrupt.docx"
        write_docx(other_source, "Another Analyst")
        other_doc = extract(other_source, self.today)
        self.cache.mkdir()
        (self.cache / f"{other_doc.sha256}.json").write_text("{invalid JSON", encoding="utf-8")
        result = self.run_evaluation()
        self.assertEqual(result["summary"]["resumes"], 0)
        self.assertEqual(result["summary"]["files_seen"], 2)
        skipped = {row["file"]: row["reason"] for row in result["summary"]["skipped"]}
        self.assertEqual(set(skipped), {self.source.name, other_source.name})
        self.assertIn("No matching validated cache", skipped[self.source.name])
        self.assertTrue(skipped[other_source.name])
        self.assertEqual(result["findings"], [])

    def test_compare_cli_creates_output_and_keeps_optional_columns_from_later_rows(self):
        self.save_record()
        different = extraction_record()
        different.experiences[0].employer = "Unrelated Robotics"
        self.save_record(different, directory=self.compare)
        second_source = self.raw / "second.docx"
        write_docx(second_source, "Second Analyst")
        second_doc = extract(second_source, self.today)
        self.save_record(doc=second_doc)
        self.save_record(doc=second_doc, directory=self.compare)
        self.assertFalse(self.out.exists())

        with patch("builtins.print"):
            evaluate.main([
                "--input", str(self.raw), "--cache", str(self.cache), "--out", str(self.out),
                "--compare", str(self.compare), "--gold", str(self.gold), "--today", self.today.isoformat(),
            ])

        columns, rows = self.read_report("agreement.csv")
        self.assertIn("roles.start", columns)
        by_file = {row["file"]: row for row in rows}
        self.assertEqual(by_file[self.source.name]["roles.start"], "")
        self.assertEqual(float(by_file[second_source.name]["roles.start"]), 1.0)
        summary = json.loads((self.out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["compared_resumes"], 2)
        self.assertEqual(summary["comparison_skipped"], [])
        # Optional metrics average only the rows where role alignment was possible.
        self.assertEqual(summary["agreement"]["roles.start"], 1.0)

    def test_empty_rerun_clears_stale_findings_scores_and_agreement(self):
        self.save_record()
        self.save_record(directory=self.compare)
        self.gold.mkdir()
        (self.gold / "label.json").write_text(json.dumps({
            "source_file": self.doc.file, "sha256": self.doc.sha256,
            "fields": {"full_name": "Example Analyst"},
        }), encoding="utf-8")
        first = self.run_evaluation(gold_dir=self.gold, compare_dir=self.compare)
        for key in ("findings", "scores", "agreement"):
            self.assertTrue(first[key], key)
        self.source.unlink()
        second = self.run_evaluation(gold_dir=self.gold, compare_dir=self.compare)
        for name in ("findings.csv", "scores.csv", "agreement.csv"):
            columns, rows = self.read_report(name)
            self.assertTrue(columns, name)
            self.assertEqual(rows, [], name)
        self.assertEqual(json.loads((self.out / "findings.json").read_text(encoding="utf-8")), [])
        self.assertEqual(second["summary"]["resumes"], 0)
        self.assertEqual(second["summary"]["gold_scored_resumes"], 0)
        self.assertEqual(second["summary"]["compared_resumes"], 0)
        self.assertNotIn("gold", second["summary"])
        self.assertNotIn("agreement", second["summary"])

    def test_csv_findings_escape_formula_values_without_changing_json(self):
        record = extraction_record()
        record.full_name = "=HYPERLINK(unsafe)"
        self.save_record(record)
        result = self.run_evaluation()
        _, rows = self.read_report("findings.csv")
        name_finding = next(row for row in rows if row["field"] == "full_name")
        self.assertEqual(name_finding["candidate"], "'=HYPERLINK(unsafe)")
        self.assertEqual(name_finding["value"], "'=HYPERLINK(unsafe)")
        original_finding = next(row for row in result["findings"] if row["field"] == "full_name")
        self.assertEqual(original_finding["value"], record.full_name)

    def test_gold_for_a_different_source_or_version_is_skipped(self):
        self.save_record()
        self.gold.mkdir()
        for name, source, content_hash in (
            ("old_version.json", self.doc.file, "0" * 64),
            ("other_source.json", "missing.docx", self.doc.sha256),
        ):
            (self.gold / name).write_text(json.dumps({
                "source_file": source, "sha256": content_hash,
                "fields": {"full_name": "Example Analyst"},
            }), encoding="utf-8")
        result = self.run_evaluation(gold_dir=self.gold)
        self.assertEqual(result["scores"], [])
        skipped = {row["file"]: row["reason"] for row in result["summary"]["gold_skipped"]}
        self.assertIn("different version", skipped["old_version.json"])
        self.assertIn("No evaluated source", skipped["other_source.json"])
        self.assertEqual(result["summary"]["gold_scored_resumes"], 0)

    def test_gold_distinguishes_explicit_absence_from_unlabelled_values(self):
        entry = self.save_record()
        x = entry["extraction"]
        candidate = enrich(entry, self.doc.to_dict(), self.today)
        unlabelled = {"fields": {"full_name": None, "email": None}, "roles": None, "education": None}
        self.assertEqual(evaluate.score_against_gold(candidate, x, unlabelled), [])
        absent = {"fields": {"email": "", "phone": "", "current_employer": ""},
                  "roles": [], "education": []}
        scores = {(row["field"], row["metric"]): row["score"]
                  for row in evaluate.score_against_gold(candidate, x, absent)}
        self.assertEqual(scores[("phone", "match")], 1.0)
        self.assertEqual(scores[("email", "match")], 0.0)
        self.assertEqual(scores[("current_employer", "match")], 0.0)
        for metric in ("precision", "recall"):
            self.assertEqual(scores[("roles", metric)], 0.0)
            self.assertEqual(scores[("education", metric)], 1.0)

        empty = extraction_record()
        empty.contact.email = None
        empty.experiences = []
        empty_entry = self.save_record(empty)
        empty_candidate = enrich(empty_entry, self.doc.to_dict(), self.today)
        empty_scores = evaluate.score_against_gold(empty_candidate, empty_entry["extraction"], absent)
        self.assertTrue(empty_scores)
        self.assertTrue(all(row["score"] == 1.0 for row in empty_scores))

    def test_gold_email_matching_preserves_address_punctuation(self):
        entry = self.save_record()
        candidate = enrich(entry, self.doc.to_dict(), self.today)
        for labelled, predicted, expected in (
            ("a.b@example.com", "ab@example.com", 0.0),
            ("a+b@example.com", "ab@example.com", 0.0),
            ("a-b@example.com", "ab@example.com", 0.0),
            ("ab@example-domain.com", "ab@exampledomain.com", 0.0),
            (" a.b+tag@example-domain.com ", "a.b+tag@example-domain.com", 1.0),
        ):
            with self.subTest(labelled=labelled, predicted=predicted):
                entry["extraction"]["contact"]["email"] = predicted
                rows = evaluate.score_against_gold(candidate, entry["extraction"],
                                                   {"fields": {"email": labelled}})
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["score"], expected)

    def test_grounding_checks_unquoted_and_curly_quoted_inconsistency_evidence(self):
        entry = self.save_record()
        candidate = enrich(entry, self.doc.to_dict(), self.today)
        source = evaluate.Source("Example Analyst works at Example Capital.")
        for evidence, fragments, missing in (
            ("Example Capital", 1, 0),
            ("Invented employer Atlantis", 1, 1),
            ("“Example Capital” / “Invented employer Atlantis”", 2, 1),
        ):
            with self.subTest(evidence=evidence):
                entry["extraction"]["inconsistencies"] = [{
                    "description": "Employer names disagree.", "evidence": evidence, "severity": "medium",
                }]
                findings, stats = evaluate.grounding(source, candidate, entry["extraction"])
                evidence_findings = [row for row in findings if row["field"] == "inconsistencies.evidence"]
                self.assertEqual(stats["evidence_fragments"], fragments)
                self.assertEqual(stats["evidence_missing"], missing)
                self.assertEqual(len(evidence_findings), missing)
                if missing:
                    self.assertEqual(evidence_findings[0]["value"], "Invented employer Atlantis")

    def test_gold_nested_empty_dates_score_absence_and_null_dates_remain_unlabelled(self):
        entry = self.save_record()
        candidate = enrich(entry, self.doc.to_dict(), self.today)
        x = entry["extraction"]
        x["education"] = [{
            "institution": "Example University", "degree": "Bachelor of Science", "degree_level": "bachelor",
            "field": None, "location": None, "start_year": None, "end_year": 2020, "grade": None,
        }]
        gold = {
            "roles": [{"employer": "Example Capital", "start": "", "end": "",
                       "title": None, "employment_type": None}],
            "education": [{"institution": "Example University", "end_year": "", "degree_level": None}],
        }
        target_fields = {"roles.start", "roles.end", "education.end_year"}
        for start, end, degree_year, expected in (
            ("2020-01", "present", 2020, 0.0),
            (None, None, None, 1.0),
        ):
            with self.subTest(predicted_dates=(start, end, degree_year)):
                x["experiences"][0].update(start=start, end=end)
                x["education"][0]["end_year"] = degree_year
                scores = {row["field"]: row["score"] for row in evaluate.score_against_gold(candidate, x, gold)
                          if row["field"] in target_fields}
                self.assertEqual(scores, {field: expected for field in target_fields})

        gold["roles"][0].update(start=None, end=None)
        gold["education"][0]["end_year"] = None
        rows = evaluate.score_against_gold(candidate, x, gold)
        self.assertTrue(rows)  # Role/education presence is still labelled and scored.
        self.assertFalse(any(row["field"] in target_fields for row in rows))

    def test_empty_self_test_reports_not_run(self):
        result = evaluate.self_test([])
        self.assertEqual(result["status"], "not_run")
        self.assertEqual(result["rows"], 0)
        self.assertIsNone(result["passed"])
        self.assertIsNone(result["oracle_mean"])
        self.assertIsNone(result["null_mean"])

    def test_gold_templates_preserve_same_stem_formats_versions_and_existing_labels(self):
        # Template generation only needs source identity, so no fake PDF parser is needed.
        records = [({"source_file": name, "document": {"sha256": content_hash}}, {})
                   for name, content_hash in (
                       ("resume.docx", "a" * 64), ("resume.pdf", "a" * 64), ("resume.docx", "b" * 64),
                   )]
        written = evaluate.make_gold_template(self.gold, records)
        labels = [path for path in written if path.suffix == ".json"]
        self.assertEqual(len(labels), 3)
        self.assertEqual(len({path.name for path in labels}), 3)
        for path in labels:
            label = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(all(value is None for value in label["fields"].values()))
            self.assertIsNone(label["roles"])
            self.assertIsNone(label["education"])
        reviewed = json.loads(labels[0].read_text(encoding="utf-8"))
        reviewed["labelled_by"] = "Reviewer"
        reviewed["fields"]["full_name"] = "Verified Analyst"
        labels[0].write_text(json.dumps(reviewed), encoding="utf-8")
        before = labels[0].read_bytes()
        self.assertEqual(evaluate.make_gold_template(self.gold, records), [])
        self.assertEqual(labels[0].read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
