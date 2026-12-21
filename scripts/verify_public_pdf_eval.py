"""Verify saved public-archive PDF evidence offline; do not invoke stored code."""
from argparse import ArgumentParser
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import pymupdf


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pdf_text(raw):
    raw = re.sub(r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])", "", raw)
    raw = raw.replace("\u00ad", "").replace("\uf06f", "").replace("\uf06e", "")
    return " ".join(re.sub(r"^\([a-z]\)\s+", "", raw.strip()).split())


def verify(root):
    def path(name):
        p = root / name
        check(p.resolve() == p and p.parent == root and p.is_file(), f"Missing or unsafe artifact: {name}")
        return p

    def get(name):
        return json.loads(path(name).read_text(encoding="utf-8"))

    def digest(name):
        return sha(path(name).read_bytes())

    frozen, report, receipt = (get(name) for name in ("frozen.json", "report.json", "extraction-index.json"))
    check(digest("frozen.json") == report["frozen_sha256"], "Frozen plan changed")
    check(digest("original.json") == frozen["baseline_sha256"], "Original baseline changed")
    check(digest("blocks.json") == receipt["block_sha256"], "Extracted blocks changed")
    check(digest("archive.sqlite3") == receipt["index_sha256"], "Index changed")
    for name in ("plan.json", "sources.json", "orientation.pdf", "cfr.pdf", "archive-adapter-final.py.txt", "extraction-index.json"):
        expected = [value for key, value in frozen["assets"].items() if Path(key).name == name]
        check(expected == [digest(name)], f"Frozen input changed: {name}")
    check(report["attempts"] <= get("plan.json")["max_requests"] and report["retries"] == 0, "Budget exceeded")
    known, docs = get("blocks.json"), get("sources.json")["docs"]
    check(set(docs) == {"orientation", "cfr"}, "Unsupported PDF collection for this checker")
    grouped = defaultdict(lambda: defaultdict(list))
    for key, block in known.items():
        grouped[block["doc"]][block["page"]].append((key, block))
    pages = 0
    for doc_id, meta in docs.items():
        name = doc_id + ".pdf"
        pdf_digest = digest(name)
        check(pdf_digest == meta["sha256"], f"PDF changed: {name}")
        with pymupdf.open(path(name)) as pdf:
            check(len(pdf) == meta["pdf_pages"], f"Page count changed: {name}")
            for number, expected in grouped[doc_id].items():
                check(type(number) is int and 1 <= number <= len(pdf), f"Invalid physical page: {name}")
                page = pdf[number - 1]
                blocks = {num: (coords, raw, kind) for *coords, raw, num, kind in page.get_text("blocks")}
                printed = str(number if doc_id == "orientation" else number + 720)
                footer = "Researcher Orientation " + printed if doc_id == "orientation" else printed
                check(any(" ".join(raw.split()) == footer for _, raw, _ in blocks.values()), f"Printed page missing: {name} {number}")
                pages += 1
                for key, b in expected:
                    coords, raw, kind = blocks[b["block"]]
                    check(kind == 0 and key == b["id"] and b["printed"] == printed and b["url"] == meta["url"], key)
                    check(b["pdf_sha256"] == pdf_digest and b["bbox_points"] == [round(v, 4) for v in coords], key)
                    check(b["raw_sha256"] == sha(raw.encode()) and b["text"] == pdf_text(raw)
                          and b["text_sha256"] == sha(b["text"].encode()), f"Text does not match PDF: {key}")
    verified_spans = 0
    for row in report["rows"]:
        cid = row["id"]
        check(isinstance(cid, str) and re.fullmatch(r"[A-Z0-9_-]{1,20}", cid), "Invalid case ID")
        saved = get(cid + "-result.json")
        check(saved["metrics"] == row, f"Result metrics changed: {cid}")
        if not row["paid"]:
            continue
        raw = saved["provider_content"]
        check(isinstance(raw, str) and sha(raw.encode()) == saved["provider_content_sha256"], f"Provider transcript changed: {cid}")
        for stage in ("raw", "final"):
            for span in row[stage]["source_spans"]:
                key = span["block"]
                b = known[key]
                lo, hi = span["text_char_range"]
                check(row["provenance"][span["citation"]] == key and span["page"] == b["page"]
                      and span["printed"] == b["printed"] and span["official_url"] == b["url"]
                      and span["source_sha"] == b["pdf_sha256"], f"Wrong provenance: {cid} {stage}")
                check(0 <= lo < hi <= len(b["text"]) and b["text"][lo:hi] in row[stage]["quotes"][key],
                      f"Wrong normalized-text span: {cid} {stage}")
                verified_spans += 1
    return {"pdfs": len(docs), "physical_pages": pages, "text_blocks": len(known), "verified_quote_spans": verified_spans,
            "saved_strict": report["final_exact"], "saved_positive_cases": report["planned"],
            "saved_guard_pass": report["guard_pass"], "saved_guard_cases": report["guard_count"],
            "saved_provider_attempts": report["attempts"], "report_sha256": digest("report.json"), "new_provider_calls": 0}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="A completed original or fresh public-PDF run inside project var/")
    args = parser.parse_args()
    root = args.run_dir.absolute()
    var = Path(__file__).resolve().parents[1] / "var"
    check(root.resolve() == root and root.parent == var, "Use a direct, non-symlink child of project var/")
    print(json.dumps(verify(root), ensure_ascii=False))


if __name__ == "__main__":
    main()
