"""Read-only lexical adapter for the public digital PDF evaluation, not native RAG."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from time import monotonic


STOP = set((
    "in on the a an at of for and or to if as it still be what which who when where how why "
    "may must should only is are was do does did can could would please give quote relevant "
    "complete sentence written publication rule about each both separately not from instead "
    "including use using according under instructions orientation cfr nara document documents "
    "research researcher records record compare tell says include here this that with"
).split())


def terms(text):
    return sorted(set(re.findall(r"[a-z][a-z]+|\d+", text.casefold())) - STOP)


def or_query(words):
    return " OR ".join(f'"{word}"' for word in words)


COUNT_TARGET = re.compile(
    r"\A\s*how many\s+([a-z][a-z -]{0,70}?)\s+"
    r"(?:can|could|may|might|must|should|do|does|did|is|are|was|were|will|would|has|have)\b",
    re.I,
)


def count_anchor(question):
    match = COUNT_TARGET.match(question)
    subject = terms(match[1]) if match else []
    return or_query(subject) if len(subject) > 1 else ""


class PdfSearch:
    def __init__(self, root):
        self.root = Path(root).resolve()
        index = self.root / "archive.sqlite3"
        block_bytes = (self.root / "blocks.json").read_bytes()
        receipt = json.loads((self.root / "extraction-index.json").read_bytes())
        self.sha = sha256(index.read_bytes()).hexdigest()
        if (self.sha != receipt["index_sha256"]
                or sha256(block_bytes).hexdigest() != receipt["block_sha256"]):
            raise ValueError("PDF evaluation index or blocks changed")
        self.blocks = json.loads(block_bytes)
        self.db = sqlite3.connect(index.as_uri() + "?mode=ro", uri=True)

    def close(self):
        self.db.close()

    def _rank(self, expression, scope, k):
        sql = "SELECT id FROM corpus WHERE corpus MATCH ?"
        args = [expression]
        if scope != "all":
            sql += " AND doc=?"
            args.append(scope)
        return [row[0] for row in self.db.execute(sql + " ORDER BY bm25(corpus),id LIMIT ?", [*args, k])]

    def _rank_scope(self, question, k, anchor=""):
        scopes = [name for name in ("orientation", "cfr") if re.search(rf"\b{name}\b", question, re.I)]
        query = or_query(terms(question))
        if query and anchor:
            query = f"({query}) AND ({anchor})"
        return scopes, {scope: self._rank(query, scope, k) if query else [] for scope in scopes or ["all"]}

    def rank(self, question, k=5):
        return self._rank_scope(question, k)

    def search(self, question, method="bm25", k=6):
        if method != "bm25":
            raise ValueError("PDF evaluation only supports BM25")
        start = monotonic()
        scopes, rankings = self._rank_scope(question, 1, count_anchor(question))
        picked = [ids[0] for ids in rankings.values() if ids]
        hits = []
        for block_id in picked:
            block = self.blocks[block_id]
            hits.append({
                "kind": "pdf_field", "entry_id": block["doc"], "chunk_id": block_id,
                "name": block["name"], "label": "Official text", "scope": "public_digital_pdf",
                "text": block["text"], "evidence": [{
                    "block_id": block_id, "start": 0, "end": len(block["text"]),
                    "bbox_0_1000": block["bbox_0_1000"], "source": {
                        "source_document": block["doc"], "source_pdf_page": block["page"],
                        "source_printed_page": block["printed"], "source_sha256": block["pdf_sha256"],
                        "official_url": block["url"],
                    },
                }],
            })
        status = "no_match" if not hits else "partial_evidence" if len(hits) < len(scopes) else "evidence_found"
        return {
            "status": status, "method": method, "request": {"document_scope": scopes},
            "hits": hits, "structured_hits": [], "missing_fields": [],
            "release_content_id": self.root.name, "index_sha256": self.sha,
            "latency_ms": round((monotonic() - start) * 1000, 3),
        }
