from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from agents.conversation_store import ConversationStore
from scripts.public_pdf_eval_adapter import PdfSearch
from tcm.rag_api import create_router
from tcm.rag_pipeline import RagPipeline


def fixture(root):
    blocks = {}
    for doc, i, text in (
        ("cfr", 1, "Only staff may use the copying board."),
        ("cfr", 2, "Readers may make three copies from microfilm when others are waiting."),
        ("orientation", 1, "Readers may borrow two storage boxes until closing."),
    ):
        key = f"{doc}-{i}"
        blocks[key] = dict(doc=doc, name=doc, page=2, printed="2", text=text,
                           pdf_sha256="fixture", url="https://example.invalid", bbox_0_1000=[0, 0, 2, 2])
    index = root / "archive.sqlite3"
    with closing(sqlite3.connect(index)) as db:
        db.execute('CREATE VIRTUAL TABLE corpus USING fts5(id UNINDEXED, doc UNINDEXED, body, tokenize="porter unicode61")')
        db.executemany("INSERT INTO corpus(id,doc,body) VALUES(?,?,?)",
                       [(key, block["doc"], block["text"]) for key, block in blocks.items()])
        db.commit()
    packed = json.dumps(blocks).encode()
    (root / "blocks.json").write_bytes(packed)
    (root / "extraction-index.json").write_text(json.dumps(dict(
        index_sha256=sha256(index.read_bytes()).hexdigest(), block_sha256=sha256(packed).hexdigest())))


class LocalModel:
    def __init__(self):
        self.calls = []

    def generate(self, prompt):
        self.calls.append(prompt)
        count_sentence = (
            "If you use a microfilm reader-printer, we may limit you to three copies "
            "when others are waiting to use the machine."
        )
        return {
            "content": json.dumps({"findings": [
                {"kind": "excerpt", "supports": [{
                    "evidence_id": s["id"], "quote": count_sentence if count_sentence in s["text"] else s["text"],
                }]} for s in prompt["sources"]
            ]}),
            "stats": {"requests": 1, "outcome": "local_fixture", "usage": {}},
        }


def exercise(root, rows):
    with TemporaryDirectory() as temp:
        tmp = Path(temp)
        memory = ConversationStore(tmp / "chat.sqlite3")
        model = LocalModel()

        def run(question, compose):
            with closing(PdfSearch(root)) as search:
                return RagPipeline(search, model).run(question, compose)

        api = FastAPI()
        api.include_router(create_router(lambda: memory, lambda: "test-cookie", runner=run))
        replies = []
        with patch.dict(os.environ, {"ENABLE_RAG_WORKBENCH": "1", "ENABLE_RAG_GENERATION": "0",
                                    "RAG_RUN_DB": str(tmp / "runs.sqlite3")}), TestClient(api) as client:
            assert client.get("/rag").status_code == 200
            for i, (q, compose) in enumerate(rows):
                before = len(model.calls)
                response = client.post("/api/rag/answers", json={
                    "question": q, "compose": compose, "request_key": f"public-pdf-{i:03d}",
                })
                assert response.status_code == 200, response.text
                replies.append((response.json(), len(model.calls) - before))
        return replies


class PdfAdapterTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        fixture(self.root)

    def test_context_word_is_discovery_not_evidence_for_explicit_count_target(self):
        q = "How many hexagonal tiles does the Kyoto puzzle board contain?"
        with closing(PdfSearch(self.root)) as search:
            self.assertEqual(search.rank(q)[1]["all"], ["cfr-1"])
        (reply, calls), = exercise(self.root, [(q, True)])
        self.assertEqual((reply["status"], calls, reply["stats"]["requests"]), ("no_match", 0, 0))
        self.assertEqual(reply["bundle"]["sources"], [])

    def test_named_source_short_query_and_count_paraphrase_keep_real_evidence(self):
        rows = [
            ("How many microfilm copies may a visitor make while other readers wait?", True),
            ("CFR microfilm", False),
            ("How many storage boxes may a reader borrow until closing?", True),
        ]
        replies = exercise(self.root, rows)
        for (answer, calls), (status, total, block) in zip(replies, [
            ("composed", 1, "cfr-2"), ("original", 0, "cfr-2"), ("composed", 1, "orientation-1"),
        ], strict=True):
            self.assertEqual((answer["status"], calls), (status, total))
            self.assertEqual(answer["bundle"]["sources"][0]["provenance"]["chunk_id"], block)

