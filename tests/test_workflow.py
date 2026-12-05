import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.dataset import abstract_from_page, digest, load_pairs, manifests
from src.evaluate import MANUAL, comparison_table, worksheet
from src.experiment import run_experiment
from src.prompts import STRATEGIES, render
from src.provider import MockProvider, ProviderError, Response, synthetic_pairs
from src.schema import load_gold, parse_answer, read_json, write_json


ROOT = Path(__file__).resolve().parents[1]


class FixtureProvider(MockProvider):
    """Local fixture for exercising evaluation of the live-run format."""

    is_mock = False


class BrokenProvider(MockProvider):
    def complete(self, prompt: str) -> Response:
        if prompt.startswith("Identify") and "Compare their research questions" in prompt:
            raise ProviderError("synthetic transport error", raw="synthetic error body")
        return Response("malformed fixture", {})


class WorkflowTests(unittest.TestCase):
    def test_prompts_share_contract_and_exact_inputs(self):
        pair = synthetic_pairs()[0]
        direct, structured = (render(pair, strategy) for strategy in STRATEGIES)
        self.assertNotEqual(direct, structured)
        self.assertEqual(direct.split("\n\n", 1)[1], structured.split("\n\n", 1)[1])
        for prompt in (direct, structured):
            self.assertTrue(prompt.endswith(pair.input_block()))
            self.assertNotIn(pair.pair_id, prompt)
            self.assertNotIn("evidence_a", prompt)
            self.assertNotIn("Synthetic placeholder disagreement", prompt)

    def test_normalize_pdf_hyphenation(self):
        text = "Title\nAbstract\nAn in-\ndepth execu-\ntion study.\nKeywords"
        self.assertEqual(abstract_from_page(text, "Abstract\n", "\nKeywords"),
                         "An in-depth execution study.")
        with self.assertRaisesRegex(ValueError, "start marker"):
            abstract_from_page(text, "Missing", "Keywords")

    def test_manifests_and_input_hashes(self):
        entries = manifests(ROOT / "data/pairs")
        self.assertEqual(len(entries), 3)
        with TemporaryDirectory() as location:
            directory = Path(location)
            for entry in entries.values():
                for field in ("paper_a", "paper_b"):
                    text = f"Synthetic text for {entry['pair_id']}/{field}"
                    entry[field]["abstract_sha256"] = digest(text)
                    (directory / f"{entry['pair_id']}-{field}.txt").write_bytes(text.encode("utf-8"))
            self.assertEqual(len(load_pairs(entries, directory)), 3)
            next(directory.glob("*.txt")).write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 differs"):
                load_pairs(entries, directory)

    def test_response_schema(self):
        raw = MockProvider().complete(render(synthetic_pairs()[0], STRATEGIES[0])).text
        answer = parse_answer(raw)
        for updates in ({"conflict_type": "unknown"}, {"conflicting_claim": 7},
                        {"explanation": "Only one sentence."}, {"extra_field": "x"}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                parse_answer(json.dumps({**answer, **updates}))
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            parse_answer('{"conflicting_claim": "one", "conflicting_claim": "two"}')
        with self.assertRaises(ValueError):
            parse_answer("non-JSON")

    def test_mock_persistence_and_identical_input_hashes(self):
        with TemporaryDirectory() as location:
            directory, failures = run_experiment(synthetic_pairs(), MockProvider(), Path(location))
            self.assertEqual(failures, 0)
            self.assertEqual(read_json(directory / "run.json")["mode"], "mock")
            self.assertEqual(len(list(directory.glob("*/*/answer.json"))), 6)
            for pair in synthetic_pairs():
                first, second = [read_json(directory / pair.pair_id / strategy / "attempt.json")
                                 for strategy in STRATEGIES]
                self.assertEqual(first["input_sha256"], second["input_sha256"])
                self.assertNotEqual(first["prompt_sha256"], second["prompt_sha256"])
                for strategy in STRATEGIES:
                    attempt = directory / pair.pair_id / strategy
                    self.assertEqual(parse_answer((attempt / "raw.txt").read_text(encoding="utf-8")),
                                     read_json(attempt / "answer.json"))
            with self.assertRaisesRegex(ValueError, "finished live run"):
                worksheet(directory, Path(location), Path(location) / "mock.csv", set())

    def test_invalid_and_provider_errors_preserve_raw(self):
        with TemporaryDirectory() as location:
            directory, failures = run_experiment(synthetic_pairs(), BrokenProvider(), Path(location))
            self.assertEqual(failures, 6)
            self.assertFalse(list(directory.glob("*/*/answer.json")))
            pair_dir = directory / synthetic_pairs()[0].pair_id
            for strategy, status, raw in (
                (STRATEGIES[0], "invalid_output", "malformed fixture"),
                (STRATEGIES[1], "provider_error", "synthetic error body"),
            ):
                attempt = pair_dir / strategy
                self.assertEqual(read_json(attempt / "attempt.json")["status"], status)
                self.assertEqual((attempt / "raw.txt").read_text(encoding="utf-8"), raw)

    def test_worksheet_and_comparison_require_manual_entries(self):
        with TemporaryDirectory() as location:
            root = Path(location)
            pairs = synthetic_pairs()
            ids = {pair.pair_id for pair in pairs}
            paper = {"title": "Synthetic", "authors": "Fixture", "year": 2001,
                     "doi_or_url": "https://example.test/fixture"}
            for pair in pairs:
                write_json(root / f"{pair.pair_id}.json", {
                    "pair_id": pair.pair_id, "domain": "Synthetic", "paper_a": paper, "paper_b": paper,
                    "conflicting_claim": "Synthetic reference claim",
                    "conflict_type": "methodological_disagreement", "explanation": "Synthetic reference.",
                    "evidence_a": "Synthetic source A", "evidence_b": "Synthetic source B",
                })
            directory, _ = run_experiment(pairs, FixtureProvider(), root)
            path = root / "worksheet.csv"
            worksheet(directory, root, path, ids)
            with self.assertRaises(FileExistsError):
                worksheet(directory, root, path, ids)
            with self.assertRaisesRegex(ValueError, "manual fields"):
                comparison_table(path, ids)
            with path.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                rows = list(reader)
                fields = reader.fieldnames
            self.assertEqual(len(rows), 6)
            for row in rows:
                self.assertTrue(all(not row[field] for field in MANUAL))
                self.assertEqual(row["exact_type_match"], "yes")
                row.update(type_correct="no", claim_correct="yes", explanation_score="3")
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            table = comparison_table(path, ids)
            self.assertEqual(len(table.splitlines()), 8)
            self.assertIn("| ok | no | yes | 3 |", table)
            label_path = root / f"{pairs[0].pair_id}.json"
            label = read_json(label_path)
            label["paper_a"]["year"] = True
            write_json(label_path, label)
            with self.assertRaisesRegex(ValueError, "invalid year"):
                load_gold(root, ids)


if __name__ == "__main__":
    unittest.main()
