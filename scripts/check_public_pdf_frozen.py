"""Run optional frozen public-PDF acceptance checks outside offline CI."""
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from scripts.public_pdf_eval_adapter import PdfSearch
from tests.test_public_pdf_eval_adapter import LocalModel, exercise


class FrozenPublicPdfTests(unittest.TestCase):
    def _root(self):
        value = os.getenv("PUBLIC_PDF_EVAL_ROOT", "").strip()
        if not value:
            raise AssertionError("PUBLIC_PDF_EVAL_ROOT must be set to a frozen public-PDF run directory")
        return Path(value)

    def test_frozen_real_pdf_and_nearby_count_paraphrases(self):
        root = self._root()
        plan = json.loads((root / "plan.json").read_bytes())
        by_id = {c["id"]: c for c in plan["cases"]}
        q = by_id["N1"]["q"]
        with closing(PdfSearch(root)) as search:
            self.assertEqual(search.rank(q)[1]["all"][0], "cfr-p11-b6")
        cases = [
            (q, True),
            ("How many hexagonal tiles can you fit on a copying board?", True),
            ("How many microfilm copies may you make while others are waiting?", True),
            ("How many copies of microfilm can a visitor make on the reader-printer when others are waiting?", True),
            *((by_id[k]["q"], False) for k in ("F1", "F2", "F3", "F4")),
        ]
        results = exercise(root, cases)
        for answer, calls in results[:2]:
            self.assertEqual((answer["status"], calls, answer["stats"]["requests"]), ("no_match", 0, 0))
            self.assertEqual(answer["bundle"]["sources"], [])
        for answer, calls in results[2:4]:
            self.assertEqual((answer["status"], calls), ("composed", 1))
            prov = answer["bundle"]["sources"][0]["provenance"]
            self.assertEqual(prov["chunk_id"], "cfr-p11-b15")
            self.assertEqual(prov["evidence"][0]["source"]["source_printed_page"], "731")
        for (answer, calls), case in zip(results[4:], (by_id[k] for k in ("F1", "F2", "F3", "F4")), strict=True):
            self.assertEqual((answer["status"], calls), ("original", 0))
            self.assertEqual(
                [s["provenance"]["chunk_id"] for s in answer["bundle"]["sources"]],
                [f"{g['doc']}-p{g['page']}-b{g['block']}" for g in case["gold"]],
            )

    def test_frozen_f2_three_layer_offline_replay_and_rejection_reason(self):
        root = self._root()
        plan = json.loads((root / "plan.json").read_bytes())
        case = next(c for c in plan["cases"] if c["id"] == "F2")
        saved = json.loads((root / "F2-result.json").read_bytes())
        raw_content = saved["provider_content"]
        self.assertEqual(sha256(raw_content.encode()).hexdigest(), saved["provider_content_sha256"])

        # Layer 1: retrieval finds the exact required evidence block
        with closing(PdfSearch(root)) as search:
            retrieval = search.search(case["q"])
        self.assertEqual(retrieval["status"], "evidence_found")
        self.assertEqual([h["chunk_id"] for h in retrieval["hits"]], ["cfr-p9-b22"])
        block_text = retrieval["hits"][0]["text"]
        self.assertEqual(retrieval["hits"][0]["evidence"][0]["source"]["source_pdf_page"], 9)
        self.assertEqual(retrieval["hits"][0]["evidence"][0]["source"]["source_printed_page"], "729")

        # Layer 2: saved real DeepSeek raw reply parses cleanly and matches both gold sentences verbatim
        raw_draft = json.loads(raw_content)
        raw_quotes = [s["quote"] for f in raw_draft["findings"] for s in f["supports"]]
        self.assertEqual(raw_quotes, case["gold"][0]["need"])
        raw_spans = [[block_text.index(q), block_text.index(q) + len(q)] for q in raw_quotes]
        self.assertEqual(raw_spans, [[0, 77], [78, 148]])

        # Layer 3 (pass): replaying the exact saved DeepSeek raw reply composes cleanly
        def replay_saved(self, data):
            self.calls.append(data)
            return {"content": raw_content, "stats": {"requests": 1, "outcome": "local_saved_reply", "usage": {}}}

        with patch.object(LocalModel, "generate", replay_saved):
            (passed, calls), = exercise(root, [(case["q"], True)])
        self.assertEqual((passed["status"], calls), ("composed", 1))
        self.assertTrue(passed["validation"]["citation_and_literal_support"])
        self.assertIsNone(passed["validation"]["error"])

        # Layer 3 (fallback): same retrieved evidence + mid-section clipped quote exposes exact rejection reason
        clipped_reply = json.dumps({"findings": [
            {"kind": "excerpt", "phrase": None, "supports": [
                {"evidence_id": "E1", "quote": "You must follow our document handling instructions in §§ 1254."}
            ]}
        ]})

        def replay_clipped(self, data):
            self.calls.append(data)
            return {"content": clipped_reply, "stats": {"requests": 1, "outcome": "local_clipped_reply", "usage": {}}}

        with patch.object(LocalModel, "generate", replay_clipped):
            (rejected, calls), = exercise(root, [(case["q"], True)])
        self.assertEqual((rejected["result"]["status"], calls), ("evidence_found", 1))
        self.assertEqual(rejected["bundle"]["sources"][0]["provenance"]["chunk_id"], "cfr-p9-b22")
        self.assertEqual(rejected["status"], "original_fallback")
        self.assertEqual(rejected["reason"], "citation_or_literal_support_rejected")
        self.assertFalse(rejected["validation"]["citation_and_literal_support"])
        self.assertEqual(rejected["validation"]["error"], "Quote must retain a complete source sentence")


def main():
    root_arg = sys.argv[1] if len(sys.argv) > 1 else os.getenv("PUBLIC_PDF_EVAL_ROOT", "").strip()
    if not root_arg:
        print(
            "PUBLIC_PDF_EVAL_ROOT is not set.\n"
            "Usage: PUBLIC_PDF_EVAL_ROOT=var/rag_public_pdf_accept_43a56af87bd2 "
            ".venv/bin/python -B -m scripts.check_public_pdf_frozen",
            file=sys.stderr,
        )
        return 2
    root_path = Path(root_arg)
    if not root_path.is_dir():
        print(f"Frozen public-PDF directory does not exist: {root_path}", file=sys.stderr)
        return 2
    os.environ["PUBLIC_PDF_EVAL_ROOT"] = str(root_path)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(FrozenPublicPdfTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if (result.wasSuccessful() and not result.skipped and result.testsRun > 0) else 1


if __name__ == "__main__":
    sys.exit(main())
