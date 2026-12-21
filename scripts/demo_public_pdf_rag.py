"""Replay two frozen public-PDF cases through the current RAG API with networking blocked."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import httpx

from scripts.verify_public_pdf_eval import check, verify
from tcm.rag_model import request_body
from tcm.rag_pipeline import LIMITS
from tests.test_public_pdf_eval_adapter import LocalModel, exercise


VAR = Path(__file__).resolve().parents[1] / "var"
CASES = (
    ("D1", "rag_public_pdf_a41c7e329d58", "rag_public_pdf_retest_867f724d39bf"),
    ("F2", "rag_public_pdf_accept_43a56af87bd2", "rag_section_terminal_eval_IrrK415U"),
)


def artifact(folder, filename):
    path = VAR / folder / filename
    check(path.resolve() == path and path.is_file(), f"Missing or unsafe demo input: {folder}/{filename}")
    return path.read_bytes()


def read(folder, filename):
    return json.loads(artifact(folder, filename))


def case_row(report, case_id):
    return next(row for row in report["rows"] if row["id"] == case_id)


def show(case_id, prior, retest):
    check((VAR / prior).resolve() == VAR / prior, "Demo data must not be a symlink")
    verify(VAR / prior)
    frozen_before = read(prior, "frozen.json")
    frozen_after = read(retest, "frozen.json")
    report_after = read(retest, "report.json")
    check(sha256(artifact(retest, "frozen.json")).hexdigest() == report_after["frozen_sha256"],
          "Live retest does not match the frozen plan")
    original = read(prior, case_id + "-result.json")
    old = original["metrics"]
    new = case_row(report_after, case_id)
    raw = original["provider_content"]
    response_sha = sha256(raw.encode()).hexdigest()
    before_wire = frozen_before["wire"][case_id]["sha256"]
    if case_id == "D1":
        after_wire = frozen_after["wire"][case_id]["sha256"]
        retested = read(retest, case_id + "-result.json")
        after_response_sha = retested["provider_content_sha256"]
        check(retested["provider_content"] == raw and retested["metrics"] == new, "D1 live response changed")
        exact = new["exact"]
    else:
        after_wire = frozen_after["cases"][case_id]["request_sha256"]
        after_response_sha = new["raw_sha256"]
        exact = new["raw"]["strict"] and new["final"]["strict"]
    check(before_wire == after_wire and response_sha == original["provider_content_sha256"] == after_response_sha,
          "Historical live request or provider response differs across the retest")
    retest_stats = new.get("stats", new)
    check(old["outcome"] == retest_stats["outcome"] == "http_200" and old["requests"] == retest_stats["requests"] == 1
          and old["status"] == "original_fallback" and old["fallback_kept_originals"] and old["raw"]["content_exact"]
          and new["status"] == "composed" and exact, "Historical fallback or live retest is missing")
    question = next(c["q"] for c in read(prior, "plan.json")["cases"] if c["id"] == case_id)

    def replay(self, data):
        encoded = httpx.Request("POST", "https://api.deepseek.com/chat/completions",
                                json=request_body(data, "deepseek-flash")).content
        check(sha256(encoded).hexdigest() == before_wire, "Current request no longer matches the frozen request")
        self.calls.append(data)
        return {"content": raw, "stats": {"requests": 1, "outcome": "local_saved_reply", "usage": {}}}

    with patch.object(LocalModel, "generate", replay), patch.dict(LIMITS, {"max_output_tokens": 512}):
        (answer, local_calls), = exercise(VAR / prior, [(question, True)])
    check(answer["status"] == "composed" and local_calls == 1 and answer["stats"]["outcome"] == "local_saved_reply",
          "The current route did not compose from the saved reply")
    check(answer["bundle"]["sources"] == original["sources"], "Current evidence or source coordinates changed")
    spans = []
    for finding in answer["draft"]["findings"]:
        for citation in finding["supports"]:
            source = next(s for s in answer["bundle"]["sources"] if s["id"] == citation["evidence_id"])
            chunk = source["provenance"]["chunk_id"]
            witness, = source["provenance"]["evidence"]
            ref = witness["source"]
            quote = citation["quote"]
            offset = source["text"].index(quote)
            spans.append((chunk, ref["source_pdf_page"], ref["source_printed_page"], [offset, offset + len(quote)]))
    captured = [(s["block"], s["page"], s["printed"], s["text_char_range"]) for s in old["raw"]["source_spans"]]
    check(spans == captured and len(spans) == 2, "Current quotation spans differ from the two expected spans")
    (chunk, page, printed, _), _ = spans
    print(f"{case_id} {old['status']} -> {answer['status']} | {chunk} physical={page} printed={printed}"
          f" offsets={[value[3] for value in spans]}")
    print(f"  request_sha256={before_wire} provider_content_sha256={response_sha}")


def main():
    attempts = []

    def stop_network(event, _):
        if event in ("socket.connect", "socket.getaddrinfo"):
            attempts.append(event)
            raise RuntimeError("The interview demo is offline")

    sys.addaudithook(stop_network)
    with patch.dict("os.environ", {"ENABLE_LANGFUSE": "0", "LANGSMITH_TRACING": "false",
                                   "LANGCHAIN_TRACING_V2": "false"}):
        for case in CASES:
            show(*case)
    check(not attempts, "Unexpected network operation")
    print("Offline replay: 2/2 accepted, 0 real model calls.")


if __name__ == "__main__":
    main()
