"""Post-meeting re-translation of Vietnamese lines, a page at a time, with the summary as background.

The 2026-12 A/B (scripts/eval_translate_pages.py, gemma4:31b): paged+summary beat per-line for vi
sources (vi→zh 47:19, vi→en 43:20) and tied for zh; paged without the summary showed no gain, and
aya 8b lost on every direction. So only vi lines are redone, only when a summary exists, and only
on the summary model — re-run that script before pointing this at a different model.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Callable

from . import config, jobs, translate
from .store import Store

log = logging.getLogger("polyminutes.paged_translate")

PAGED_SOURCE_LANGS = {"vi"}


def summary_text(store: Store, session_id: int) -> str:
    """The zh summary as the A/B fed it: citation markers stripped, first 1500 chars."""
    row = store.summary(session_id)
    try:
        data = json.loads(row["json"]) if row and row["status"] in ("ok", "partial") else {}
    except ValueError:
        return ""
    return re.sub(r"\s*\[[\d\-, ]+\]", "", ((data.get("zh") or {}).get("summary") or ""))[:1500]


def translate_stage(store: Store, session_id: int, languages: list[str],
                    chat: Callable[[str], str] | None) -> None:
    # Lines a page never returns keep the per-line translations they already have.
    summary = summary_text(store, session_id)
    if not summary or chat is None:
        return
    rows = [r for r in store.lines(session_id) if r["source"]]
    terms = store.glossary()
    sent = rewritten = kept = 0
    jobs.set_progress(session_id, 0, len(rows))
    for start in range(0, len(rows), translate.PAGE_LINES):
        page = rows[start:start + translate.PAGE_LINES]
        want = {i for i, r in enumerate(page, 1)
                if r["lang"] in PAGED_SOURCE_LANGS and any(c != r["lang"] for c in languages)}
        if want:
            sent += 1
            prompt = translate.page_prompt(page, rows[max(0, start - config.CONTEXT_LINES):start],
                                           summary, terms, languages)
            got: dict[int, dict[str, str]] = {}
            for _ in range(translate.PARSE_ATTEMPTS):
                try:
                    got.update({k: v for k, v in translate.parse_page(chat(prompt), page, languages).items()
                                if k not in got})
                except jobs.Cancelled:
                    raise
                except Exception:
                    log.exception("paged translation failed at line %d", page[0]["id"])
                if want <= set(got):
                    break
            for i in sorted(want):
                row, now = page[i - 1], store.line(page[i - 1]["id"])
                # Edited (or merged away) since the read: the reply describes text that is gone.
                if i not in got or not now or (now["source"], now["lang"]) != (row["source"], row["lang"]):
                    kept += 1
                    continue
                status = "ok" if now["status"] == "translate_failed" else now["status"]
                store.replace_line(row["id"], now["source"], now["lang"], got[i], status)
                rewritten += 1
        jobs.set_progress(session_id, done=start + len(page), total=len(rows))
    log.info("translate stage: %d pages sent, %d vi lines rewritten, %d kept", sent, rewritten, kept)
