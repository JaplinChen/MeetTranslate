"""Re-translate the lines the post-meeting segment/refine stages rewrote.

`postprocess.translated_rows` translates every line before those stages run, and neither of them
translates: a line refine or punctuation rewrote kept the translation of its old text (290 of 4937
lines on the 2026-12-05 production count, punctuation-only rewrites untracked on top).
"""

from __future__ import annotations

import logging

from . import config, jobs, translate
from .store import Store

log = logging.getLogger("polyminutes.retranslate")


def snapshot(store: Store, session_id: int) -> dict[int, str]:
    return {r["id"]: r["source"] for r in store.lines(session_id)}


def changed_lines(store: Store, session_id: int, languages: list[str], before: dict[int, str],
                  translator: translate.Translator) -> int:
    """Translate again every line whose source differs from `before`. Returns lines rewritten.

    Same rolling context and glossary as `translated_rows`. A line edited by hand while this ran is
    left alone: its source no longer matches the text that was translated.
    """
    rows = store.lines(session_id)
    terms = store.glossary()
    todo = [i for i, r in enumerate(rows) if r["id"] in before and before[r["id"]] != r["source"]]
    jobs.set_progress(session_id, 0, len(todo))
    written = 0
    for n, i in enumerate(todo):
        row = rows[i]
        targets = [c for c in languages if c != row["lang"]]
        if not targets:
            continue
        context = [translate.Line(text=r["source"], lang=r["lang"], speaker=r["speaker"])
                   for r in rows[max(0, i - config.CONTEXT_LINES):i]]
        line = translate.Line(text=row["source"], lang=row["lang"], speaker=row["speaker"])
        translations, status = {}, "ok"
        try:
            translations = translator.translate(line, targets, context=context,
                                                terms=terms).translations
        except jobs.Cancelled:
            raise
        except Exception:
            log.exception("re-translation failed for line %d", row["id"])
            status = "translate_failed"
        jobs.set_progress(session_id, done=n + 1, total=len(todo))
        # A decoder failure stays visibly failed; only the translation verdict is ours to change.
        if row["status"] not in ("ok", "translate_failed"):
            status = row["status"]
        # ponytail: check-then-write outside the store lock; the dashboard locks edits until the
        # summarize stage, so the window is only an API edit landing in these microseconds.
        now = store.line(row["id"])
        if not now or now["source"] != row["source"]:
            continue
        store.replace_line(row["id"], row["source"], row["lang"], translations, status)
        written += 1
    log.info("re-translated %d/%d lines rewritten by segment/refine", written, len(todo))
    return written
