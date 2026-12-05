"""Offline A/B: per-line translation (production) vs paged whole-passage translation.

A  = translate.Translator per line, last 3 lines as context, glossary — what translated_rows does.
B0 = one request per page of lines, same glossary, previous page tail as context.
B  = B0 plus the stored meeting summary — an upper bound: production summarises after translating.

Reads the DB read-only, translates every arm with the same model on the same current `source`
text, then has a different-family local model judge A against each arm blind (X/Y randomised per
item, ties allowed). A-vs-A with identical text is the control: anything but "tie" is judge noise.
  .venv\\Scripts\\python.exe -m scripts.eval_translate_pages OUT_DIR [--sessions ..] [--selfcheck]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sqlite3
import sys
import time
import urllib.request
from pathlib import Path

from server import config, translate
from server.refine import ollama_chat
from server.store import DB_PATH, Term

LANGS = ["zh", "vi", "en"]
SIMPLIFIED = set("们这说对会时过还进个为发经现实问题应关么样认话点让给两门东车长开")
_JSON = re.compile(r"\{.*\}", re.DOTALL)


def load(db: Path, session: int, window: int):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute(
        "SELECT id, speaker, lang, source FROM line WHERE session_id=? AND source<>'' ORDER BY start",
        (session,))]
    # The window with the most Vietnamese lines, so vi-source directions get judged at all.
    best = max(range(max(1, len(rows) - window + 1)),
               key=lambda i: sum(r["lang"] == "vi" for r in rows[i:i + window]))
    rows = rows[best:best + window]
    summ = con.execute("SELECT json FROM summary WHERE session_id=?", (session,)).fetchone()
    summary = ""
    if summ:
        data = json.loads(summ[0])
        summary = re.sub(r"\s*\[[\d\-, ]+\]", "", (data.get("zh") or {}).get("summary", ""))[:1500]
    targets: dict[int, dict[str, str]] = {}
    for t in con.execute("SELECT * FROM glossary_target"):
        targets.setdefault(t["term_id"], {})[t["lang"]] = t["text"]
    terms = [Term(r["id"], r["source"], r["lang"], r["mode"], r["category"], targets.get(r["id"], {}))
             for r in con.execute("SELECT * FROM glossary")]
    return rows, summary, terms


def targets_of(lang: str) -> list[str]:
    return [c for c in LANGS if c != lang]


def run_lines(rows, chat, terms, stats, only=None):
    tr = translate.Translator(chat)
    out = []
    for i in (range(len(rows)) if only is None else only):
        r = rows[i]
        ctx = [translate.Line(c["source"], c["lang"], c["speaker"]) for c in rows[max(0, i - config.CONTEXT_LINES):i]]
        try:
            res = tr.translate(translate.Line(r["source"], r["lang"], r["speaker"]),
                               targets_of(r["lang"]), context=ctx, terms=terms)
            out.append(res.translations)
        except Exception:
            stats["failed"] += 1
            out.append({})
    return out


def run_pages(rows, chat, terms, summary, page_size, stats):
    out: list[dict] = [{} for _ in rows]
    for start in range(0, len(rows), page_size):
        page = rows[start:start + page_size]
        prompt = translate.page_prompt(page, rows[max(0, start - config.CONTEXT_LINES):start], summary, terms, LANGS)
        got: dict[int, dict] = {}
        for attempt in range(3):
            try:  # a dropped connection is one failed attempt, not the end of the run
                got.update({k: v for k, v in translate.parse_page(chat(prompt), page, LANGS).items() if k not in got})
            except OSError:
                pass
            if len(got) == len(page):
                break
            stats["page_retries"] += 1
        stats["pages"] += 1
        stats["page_complete_first_try"] += attempt == 0 and len(got) == len(page)
        missing = [i for i in range(1, len(page) + 1) if i not in got]
        stats["fallback_lines"] += len(missing)
        for i, v in zip(missing, run_lines(rows, chat, terms, stats, [start + i - 1 for i in missing])):
            got[i] = v
        for i, v in got.items():
            out[start + i - 1] = v
    return out


def judge_prompt(lang: str, page, items) -> str:
    parts = [f"You judge translations of meeting speech into {translate.language_name(lang)}. "
             "The source comes from speech recognition and may contain errors.",
             "For each item decide which translation is better: faithful meaning first, then "
             "natural phrasing, then consistency of names and terms with the surrounding lines. "
             "Answer \"tie\" when they are equally good or nearly identical.",
             "", "The passage (source lines, for context):"]
    parts += [f"  [{r['speaker'] or '?'}] {r['source']}" for r in page]
    parts.append("")
    for n, (src, x, y) in enumerate(items, 1):
        parts += [f"#{n} source: {src}", f"  X: {x}", f"  Y: {y}"]
    parts += ["", 'Reply with JSON only, e.g. {"1": "X", "2": "tie", "3": "Y"}, one key per item.']
    return "\n".join(parts)


def judge(rows, a, b, chat, page_size, rng) -> dict:
    """Counts of arm-a wins / arm-b wins / ties / unparsed, per direction."""
    tally: dict[str, dict[str, int]] = {}
    for start in range(0, len(rows), page_size):
        page = rows[start:start + page_size]
        for lang in LANGS:
            idx = [start + i for i, r in enumerate(page)
                   if r["lang"] != lang and a[start + i].get(lang) and b[start + i].get(lang)]
            if not idx:
                continue
            flips = [rng.random() < 0.5 for _ in idx]
            items = [(rows[j]["source"], *((b[j][lang], a[j][lang]) if f else (a[j][lang], b[j][lang])))
                     for j, f in zip(idx, flips)]
            m = _JSON.search(chat(judge_prompt(lang, page, items)) or "")
            try:
                verdicts = json.loads(re.sub(r",\s*}", "}", m.group(0))) if m else {}
            except json.JSONDecodeError:
                verdicts = {}
            for n, (j, f) in enumerate(zip(idx, flips), 1):
                key = f"{rows[j]['lang']}->{lang}"
                t = tally.setdefault(key, {"a": 0, "b": 0, "tie": 0, "unparsed": 0})
                v = str(verdicts.get(str(n), "")).strip().upper()
                if v == "TIE":
                    t["tie"] += 1
                elif v in ("X", "Y"):
                    t["b" if (v == "X") == f else "a"] += 1
                else:
                    t["unparsed"] += 1
    return tally


def sign_p(wins: int, losses: int) -> float:
    n, k = wins + losses, min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def leakage(arm) -> int:
    return sum(any(ch in SIMPLIFIED for ch in t.get("zh", "")) for t in arm)


def drift(rows, arm, embed) -> int:
    """Lines whose translation sits closer (bge-m3, cross-lingual) to a neighbour's source than its
    own — the id shift a paged reply makes. Short lines make this noisy: arm A is the noise floor."""
    idx = [i for i, t in enumerate(arm) if t]
    src = embed([r["source"] for r in rows])
    hyp = embed([arm[i].get("en") or next(iter(arm[i].values())) for i in idx])
    cos = lambda a, b: sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return sum(max(range(max(0, i - 1), min(len(rows), i + 2)), key=lambda j: cos(h, src[j])) != i
               for i, h in zip(idx, hyp))


def bge(texts: list[str]) -> list[list[float]]:
    req = urllib.request.Request("http://127.0.0.1:11434/api/embed", method="POST",
                                 data=json.dumps({"model": "bge-m3", "input": texts}).encode())
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())["embeddings"]


def selfcheck() -> None:
    page = [{"lang": "zh"}, {"lang": "vi"}]
    raw = 'sure ```{"1": {"vi": "a", "en": "b"}, "[2]": {"zh": "c", "en": "d"}``` '
    assert translate.parse_page(raw, page, LANGS) == {1: {"vi": "a", "en": "b"}, 2: {"zh": "c", "en": "d"}}
    assert translate.parse_page('{"1": {"vi": "a"}, "2": {"zh": "c", "en": "d"}', page, LANGS) == {2: {"zh": "c", "en": "d"}}
    assert translate.parse_page('{"translations": {"1": {"vi": "a", "en": "b"}}}', page, LANGS) == {1: {"vi": "a", "en": "b"}}
    assert translate.parse_page('{"1": {"vi": "a", "en": "b"},\n}', page, LANGS) == {1: {"vi": "a", "en": "b"}}
    assert translate.parse_page("no json", page, LANGS) == {}
    assert abs(sign_p(10, 0) - 2 / 1024) < 1e-12 and sign_p(5, 5) == 1.0
    assert leakage([{"zh": "我們"}, {"zh": "我们"}]) == 1
    print("selfcheck ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", type=Path)
    ap.add_argument("--sessions", type=int, nargs="+", default=[23, 22, 9, 8])
    ap.add_argument("--window", type=int, default=45)
    ap.add_argument("--page", type=int, default=15)
    ap.add_argument("--model", default="aya-expanse:8b")
    ap.add_argument("--judge", default="qwen3.6:27b")
    ap.add_argument("--db", type=Path, default=DB_PATH)
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    if args.selfcheck:
        return selfcheck()
    if not args.out: ap.error("OUT_DIR is required")
    args.out.mkdir(parents=True, exist_ok=True)
    arms_path = args.out / "arms.json"

    # Translation first, judging after: alternating would make Ollama swap models on every call.
    data = json.loads(arms_path.read_text("utf-8")) if arms_path.exists() else {}
    line_chat = ollama_chat(args.model, timeout=translate.LIVE_TIMEOUT)
    page_chat = ollama_chat(args.model, timeout=600, num_predict=4000)
    page_chat("Reply OK.")  # a 31b model takes ~2 min to load, past the 30 s per-line timeout
    for s in (s for s in args.sessions if str(s) not in data):
        rows, summary, terms = load(args.db, s, args.window)
        entry = {"rows": rows, "stats": {}, "secs": {}}
        for arm, fn in (("A", lambda st: run_lines(rows, line_chat, terms, st)),
                        ("B0", lambda st: run_pages(rows, page_chat, terms, "", args.page, st)),
                        ("B", lambda st: run_pages(rows, page_chat, terms, summary, args.page, st))):
            st = {"failed": 0, "pages": 0, "page_retries": 0, "page_complete_first_try": 0, "fallback_lines": 0}
            t0 = time.time()
            entry[arm], entry["stats"][arm] = fn(st), st
            entry["secs"][arm] = round(time.time() - t0, 1)
            print(f"session {s} {arm}: {entry['secs'][arm]}s {st}", flush=True)
        data[str(s)] = entry
        arms_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), "utf-8")

    judge_chat = ollama_chat(args.judge, timeout=900, num_ctx=16384, num_predict=1500)
    rng = random.Random(7)
    report: dict = {"judge": args.judge, "model": args.model, "sessions": {}, "total": {}}
    for s, entry in data.items():
        rows = entry["rows"]
        rep = {"secs": entry["secs"], "stats": entry["stats"],
               "zh_simplified_lines": {k: leakage(entry[k]) for k in ("A", "B0", "B")},
               "drifted_lines": {k: drift(rows, entry[k], bge) for k in ("A", "B0", "B")}}
        for name, other in (("A_vs_B", "B"), ("A_vs_B0", "B0"), ("A_vs_A", "A")):
            rep[name] = judge(rows, entry["A"], entry[other], judge_chat, args.page, rng)
            for d, t in rep[name].items():
                tot = report["total"].setdefault(name, {}).setdefault(d, {"a": 0, "b": 0, "tie": 0, "unparsed": 0})
                tot.update({k: tot[k] + t[k] for k in t})
            print(f"session {s} {name}: {rep[name]}", flush=True)
        report["sessions"][s] = rep
    for t in (t for dirs in report["total"].values() for t in dirs.values()):
        t["p"] = round(sign_p(t["a"], t["b"]), 4)
    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(report["total"], indent=1))


if __name__ == "__main__":
    sys.exit(main())
