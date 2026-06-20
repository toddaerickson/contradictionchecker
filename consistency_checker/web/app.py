"""FastAPI + HTMX web UI for the consistency checker — ADR-0007.

The web layer is a presentation layer over ``pipeline.ingest``,
``pipeline.check``, the assertion store, and the audit logger. No new
business logic — every route delegates to those four surfaces. Templates
under ``templates/`` are prefixed ``cc_`` to avoid filename collisions in
mixed-app deployments; partials use ``cc__<name>.html``.
"""

from __future__ import annotations

import asyncio
import csv
import html
import io
import json
import math
import re
import secrets
import shutil
import sqlite3
import uuid
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import BackgroundTasks, FastAPI, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from consistency_checker.audit.logger import AuditLogger
from consistency_checker.cli.warnings import (
    render_corpus_warning,
    render_fragmentation_warning,
    render_identification_failure_notice,
    summarize_buckets,
)
from consistency_checker.config import Config, load_local_env
from consistency_checker.corpus.chunker import chunk_document
from consistency_checker.corpus.junk_filter import JunkAudit
from consistency_checker.corpus.loader import load_path
from consistency_checker.corpus.ocr import OcrAudit
from consistency_checker.index.assertion_store import AssertionStore, CrossCorpusDocumentError
from consistency_checker.index.embedder import Embedder, embed_pending
from consistency_checker.index.faiss_store import FaissStore
from consistency_checker.logging_setup import get_logger
from consistency_checker.pipeline import default_per_call_costs

if TYPE_CHECKING:
    from consistency_checker.check.definition_judge import DefinitionJudge
    from consistency_checker.check.llm_judge import Judge
    from consistency_checker.check.multi_party_judge import MultiPartyJudge
    from consistency_checker.check.nli_checker import NliChecker
    from consistency_checker.extract.atomic_facts import Extractor

_log = get_logger(__name__)

WEB_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"

# Raw exception text can carry absolute paths and provider/SDK error strings,
# and the run's error_message is rendered verbatim in the failed-stats UI; keep
# the stored value generic and route the detail to the logs instead.
_GENERIC_FAILURE_MESSAGE = "The check failed. See server logs for details."


VERDICT_LABELS: dict[str, str] = {
    "confirmed": "Real issue",
    "false_positive": "Not an issue",
    "dismissed": "Dismissed",
}

# ADR-0017 Phase 3: SSE progress polling cadence + cap. The cap is generous (1h)
# so a long check doesn't kill the stream; tests monkeypatch these to make the
# generator exit in deterministic, sub-second time.
PROGRESS_POLL_SECONDS: float = 1.0
PROGRESS_MAX_ITERATIONS: int = 3600
# After a run transitions to done/failed (or when no run exists), keep streaming
# for a short tail so the row settles cleanly in the sidebar before the SSE
# extension closes. Tests set this to 0.
PROGRESS_DONE_TAIL_SECONDS: float = 5.0
# SSE `retry:` directive (ms) sent before an *intentional* stream close (run
# finished / no run / server error). The bundled htmx-sse extension does not
# support `sse-close`, so the browser's native EventSource would otherwise
# reconnect every few seconds against an endpoint with nothing left to stream.
# A large retry parks that reconnect until the row is re-rendered (which drops
# the SSE element entirely) on the next `run-started` refresh. The active-run
# poll deliberately does NOT set this, so a mid-run network blip still recovers
# on the default ~3s retry.
PROGRESS_NO_RECONNECT_SSE: str = "retry: 86400000\n\n"


def _generate_upload_id() -> str:
    """Per-upload directory name: timestamp + short random suffix.

    Sortable on disk; the random suffix prevents collisions when two browsers
    submit in the same wall-clock second.
    """
    return f"{datetime.now().strftime('%Y-%m-%dT%H-%M-%S')}_{secrets.token_hex(4)}"


def _require_filename(file: UploadFile) -> str:
    """Return the upload's filename or raise 400.

    Routes pre-filter to truthy filenames, but an ``assert`` for that invariant
    is stripped under ``python -O``; this guard always runs.
    """
    filename = file.filename
    if not filename:
        raise HTTPException(status_code=400, detail="File is missing a filename")
    return filename


def _document_label(doc: Any, fallback_doc_id: str) -> str:
    """Best display label for a Document — title, then source path, then doc id."""
    if doc is None:
        return fallback_doc_id
    return doc.title or doc.source_path or fallback_doc_id


def _truncate(text: str, n: int) -> str:
    """Trim ``text`` to at most ``n`` chars with a trailing ellipsis."""
    return text if len(text) <= n else text[: max(0, n - 1)] + "…"


def _infer_run_status(run: Any) -> str:
    """``"none"`` when no run exists; otherwise the row's ``run_status``."""
    return "none" if run is None else str(run.run_status)


def _count_total_findings(
    store: AssertionStore, detector_type: str, *, corpus_id: str | None = None
) -> int:
    """Total findings of the given detector type.

    When ``corpus_id`` is None, counts across all corpora (used by the
    verdict-toast global count). When set, scopes to runs on that corpus
    so the per-corpus drawer counter denominator matches the findings
    actually shown. multi_party_findings lives in its own table.
    """
    if detector_type == "multi_party":
        if corpus_id is None:
            row = store._conn.execute(
                "SELECT COUNT(*) FROM multi_party_findings "
                "WHERE judge_verdict = 'multi_party_contradiction'"
            ).fetchone()
        else:
            row = store._conn.execute(
                "SELECT COUNT(*) FROM multi_party_findings mpf "
                "JOIN pipeline_runs pr ON mpf.run_id = pr.run_id "
                "WHERE mpf.judge_verdict = 'multi_party_contradiction' "
                "AND pr.corpus_id = ?",
                (corpus_id,),
            ).fetchone()
        return int(row[0])
    if corpus_id is None:
        row = store._conn.execute(
            "SELECT COUNT(*) FROM findings WHERE detector_type = ?",
            (detector_type,),
        ).fetchone()
    else:
        row = store._conn.execute(
            "SELECT COUNT(*) FROM findings f "
            "JOIN pipeline_runs pr ON f.run_id = pr.run_id "
            "WHERE f.detector_type = ? AND pr.corpus_id = ?",
            (detector_type, corpus_id),
        ).fetchone()
    return int(row[0])


def _progress_estimate(run: Any) -> str | None:
    """Human-readable time-remaining estimate; None when not enough data."""
    if not run.started_at or not run.n_pairs_gated or not run.n_pairs_judged:
        return None
    elapsed = (datetime.now(UTC).replace(tzinfo=None) - run.started_at).total_seconds()
    if elapsed <= 0 or run.n_pairs_judged <= 0:
        return None
    rate = run.n_pairs_judged / elapsed
    remaining = (run.n_pairs_gated - run.n_pairs_judged) / rate
    if remaining < 60:
        return f"About {max(1, int(remaining))}s remaining"
    if remaining < 3600:
        return f"About {int(remaining / 60)}m remaining"
    return f"About {int(remaining / 3600)}h remaining"


def _live_counters(run: Any, audit: Any = None) -> dict[str, Any]:
    """Counters in a shape shared by the live and final stats templates."""
    n_multi_party_findings = (
        sum(1 for _ in audit.iter_multi_party_findings(run_id=run.run_id))
        if audit is not None
        else None
    )
    n_definition_pairs_judged = (
        sum(
            1
            for _ in audit.iter_findings(
                run_id=run.run_id, detector_type="definition_inconsistency"
            )
        )
        if audit is not None
        else None
    )
    n_definition_findings = (
        sum(
            1
            for _ in audit.iter_findings(
                run_id=run.run_id,
                verdict="definition_divergent",
                detector_type="definition_inconsistency",
            )
        )
        if audit is not None
        else None
    )
    return {
        "run_id": run.run_id,
        "run_corpus_id": run.corpus_id,
        "n_assertions": run.n_assertions,
        "n_pairs_gated": run.n_pairs_gated,
        "n_pairs_judged": run.n_pairs_judged,
        "n_findings": run.n_findings,
        "n_multi_party_findings": n_multi_party_findings,
        "n_definition_pairs_judged": n_definition_pairs_judged,
        "n_definition_findings": n_definition_findings,
        "error_message": run.error_message,
        "progress_estimate": _progress_estimate(run),
        "started_at": run.started_at.isoformat(timespec="seconds") if run.started_at else None,
        "finished_at": run.finished_at.isoformat(timespec="seconds") if run.finished_at else None,
    }


def _filename_slug(name: str, *, fallback: str) -> str:
    """Slugify a corpus name for a download filename (e.g. 'Atkins v2' -> 'atkins-v2').

    Corpus names are validated to exclude path separators, but can still carry
    spaces/punctuation; collapse anything outside [A-Za-z0-9._-] to a single
    dash. Falls back to the corpus id if the name slugs to nothing.
    """
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-.").lower()
    return slug or fallback


def _empty_text_files_from_notes(notes: str | None) -> list[str]:
    """Parse an ingest run's ``notes`` JSON for files that yielded no text (C).

    Returns ``[]`` on any malformed/legacy value — the field is advisory and
    must never break progress rendering.
    """
    if not notes:
        return []
    try:
        data = json.loads(notes)
    except (ValueError, TypeError):
        return []
    files = data.get("empty_text_files") if isinstance(data, dict) else None
    return [str(f) for f in files] if isinstance(files, list) else []


def _ingest_progress_label(snapshot: dict[str, Any], status: str) -> str:
    """Build the inline ingest progress label. Output is innerHTML'd raw, so
    every interpolated value (filenames!) is HTML-escaped here."""
    total = snapshot.get("n_files_total") or 0
    done = snapshot.get("n_files_done") or 0
    n_assertions = snapshot.get("n_assertions") or 0
    verb = {
        "pending": "Queued",
        "running": "Ingesting",
        "done": "Ingested",
        "failed": "Ingest failed",
    }.get(status, "Ingesting")
    if status == "failed":
        msg = snapshot.get("error_message") or "Ingest failed."
        return f"Ingest failed · {html.escape(str(msg))}"
    base = f"{verb} · {done}/{total} files · {n_assertions} assertions"
    empties = _empty_text_files_from_notes(snapshot.get("notes"))
    if status == "done" and empties:
        shown = ", ".join(html.escape(name) for name in empties[:3])
        more = f" +{len(empties) - 3} more" if len(empties) > 3 else ""
        base += (
            f' · <span class="cc-progress-warn">⚠ {len(empties)} file'
            f"{'' if len(empties) == 1 else 's'} had no extractable text "
            f"(scanned image / OCR unavailable): {shown}{more}</span>"
        )
    return base


def _corpus_banner_context(
    store: AssertionStore,
    config: Config,
    *,
    run_id: str | None,
    corpus_id: str | None = None,
) -> dict[str, Any]:
    """Compute the four corpus-composition warning fields for the Stats banner.

    Mirrors the CLI warnings (see ``cli/warnings.py``) so the web surface emits
    the same triggers/messages as ``consistency-check check``.

    When ``corpus_id`` is provided the banner is scoped to that corpus only so
    that multi-org warnings from other corpora do not bleed into the view.
    """
    docs = list(store.iter_documents(corpus_id=corpus_id))
    rows: list[tuple[str, str | None]] = [(d.doc_id, d.org_label) for d in docs]
    summary = summarize_buckets(rows)
    corpus_warning = render_corpus_warning(
        summary.known,
        summary.unknown_count,
        scope_enabled=config.org_scope_enabled,
    )
    fragmentation_warning = render_fragmentation_warning(summary.known)
    failures = sum(1 for d in docs if d.org_reason in {"llm_error", "truncated"})
    identification_failure_notice = render_identification_failure_notice(
        failures=failures, total=len(rows)
    )
    n_suppressed = 0
    if run_id is not None:
        row = store._conn.execute(
            "SELECT COUNT(*) FROM findings WHERE suppressed = 1 AND run_id = ?",
            (run_id,),
        ).fetchone()
        n_suppressed = row[0] if row else 0
    return {
        "corpus_warning": corpus_warning,
        "fragmentation_warning": fragmentation_warning,
        "identification_failure_notice": identification_failure_notice,
        "n_definition_pairs_suppressed": n_suppressed,
    }


MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB per file
MAX_UPLOAD_FILES = 100  # files per request
MAX_UPLOAD_TOTAL_BYTES = 500 * 1024 * 1024  # 500 MB per request (aggregate)
_ALLOWED_EXTENSIONS = frozenset({".txt", ".md", ".pdf", ".docx"})

# ADR-0017 Phase 6: the legacy 7-tab UI is gone. Its entry points
# (``GET /?legacy=1`` and every ``GET /tabs/*`` route) now return 410 Gone
# pointing at the single-page shell that replaced them.
_LEGACY_GONE_BODY = "This UI was replaced. Visit / for the new interface."

# pair_key is N segments of 16-hex joined by ':' (build_pair_key over 2+ ids).
_PAIR_KEY_RE = re.compile(r"[0-9a-f]{16}(?::[0-9a-f]{16})+")


def create_app(
    config: Config,
    *,
    extractor: Extractor | None = None,
    embedder: Embedder | None = None,
    nli_checker: NliChecker | None = None,
    judge: Judge | None = None,
    multi_party_judge: MultiPartyJudge | None = None,
    definition_judge: DefinitionJudge | None = None,
) -> FastAPI:
    """Build the FastAPI app bound to ``config``.

    Tests inject ``extractor`` / ``embedder`` / ``nli_checker`` / ``judge`` /
    ``multi_party_judge`` / ``definition_judge`` to keep ingest and check
    hermetic. In production all default to ``None`` and the app falls back
    to the same factories the CLI uses.
    """
    load_local_env()
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    app = FastAPI(
        title="consistency-checker",
        version="0.3",
        docs_url=None,  # No /docs surface for a localhost tool.
        redoc_url=None,
    )
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.state.config = config

    config.data_dir.mkdir(parents=True, exist_ok=True)
    (config.data_dir / "uploads").mkdir(parents=True, exist_ok=True)

    def _make_embedder() -> Embedder:
        if embedder is not None:
            return embedder
        from consistency_checker.pipeline import make_embedder

        return make_embedder(config)

    def _make_extractor() -> Extractor:
        if extractor is not None:
            return extractor
        from consistency_checker.pipeline import make_extractor

        return make_extractor(config)

    def _open_stores() -> tuple[AssertionStore, FaissStore, Embedder]:
        store = AssertionStore(config.db_path)
        store.migrate()
        embedder_inst = _make_embedder()
        faiss_store = FaissStore.open_or_create(
            index_path=config.faiss_path,
            id_map_path=config.faiss_path.with_suffix(".idmap.json"),
            dim=embedder_inst.dim,
        )
        return store, faiss_store, embedder_inst

    def _open_audit() -> tuple[AssertionStore, AuditLogger]:
        store = AssertionStore(config.db_path)
        store.migrate()
        return store, AuditLogger(store)

    # --- ADR-0017 single-page shell helpers ------------------------------
    #
    # The single-page shell (sidebar + findings list + New Corpus, Run
    # Check, drawer, and verdict buttons + cost gauge) is the only UI.

    _PAIR_FINDING_VERDICTS = ("contradiction", "numeric_short_circuit")
    _DEFINITION_VERDICTS = ("definition_divergent",)

    def _list_corpora_with_counts(store: AssertionStore) -> list[dict[str, Any]]:
        """Sidebar rows: corpora + per-corpus (n_assertions, n_runs, has_active_run)."""
        rows: list[dict[str, Any]] = []
        for c in store.list_corpora():
            n_assertions = store.stats(corpus_id=c.corpus_id)["assertions"]
            n_runs_row = store._conn.execute(
                "SELECT COUNT(*) FROM pipeline_runs WHERE corpus_id = ?",
                (c.corpus_id,),
            ).fetchone()
            n_runs = int(n_runs_row[0]) if n_runs_row else 0
            # Only an active (pending/running) run has live progress worth
            # streaming. Idle corpora must NOT open an SSE connection — the
            # endpoint closes immediately when idle and the browser's
            # EventSource then reconnect-loops (~every 3s). See cc_sidebar.html.
            active_row = store._conn.execute(
                "SELECT 1 FROM pipeline_runs "
                "WHERE corpus_id = ? AND run_status IN ('pending', 'running') LIMIT 1",
                (c.corpus_id,),
            ).fetchone()
            rows.append(
                {
                    "corpus_id": c.corpus_id,
                    "corpus_name": c.corpus_name,
                    "n_assertions": n_assertions,
                    "n_runs": n_runs,
                    "has_active_run": active_row is not None,
                }
            )
        return rows

    def _pick_active_corpus_id(
        store: AssertionStore, corpora: list[dict[str, Any]], requested: str | None
    ) -> str | None:
        """Honor ``?corpus=<id>`` if it points at a real corpus.

        Otherwise pick the corpus whose most recent run finished most
        recently; ties and run-less corpora fall back to the first row
        (already alphabetical via list_corpora's ORDER BY).
        """
        valid_ids = {c["corpus_id"] for c in corpora}
        if requested and requested in valid_ids:
            return requested
        if not corpora:
            return None
        row = store._conn.execute(
            "SELECT corpus_id FROM pipeline_runs "
            "WHERE corpus_id IS NOT NULL AND finished_at IS NOT NULL "
            "ORDER BY finished_at DESC LIMIT 1"
        ).fetchone()
        if row is not None and row[0] in valid_ids:
            return str(row[0])
        return str(corpora[0]["corpus_id"])

    def _most_recent_run_for_corpus(store: AssertionStore, corpus_id: str) -> dict[str, Any] | None:
        row = store._conn.execute(
            "SELECT run_id, started_at, finished_at, run_status "
            "FROM pipeline_runs WHERE corpus_id = ? "
            "ORDER BY started_at DESC, run_id DESC LIMIT 1",
            (corpus_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "run_id": row["run_id"],
            "started_at": row["started_at"],
            "completed_at": row["finished_at"] or "in progress",
            "run_status": row["run_status"],
        }

    def _collect_findings_for_run(
        store: AssertionStore,
        audit: AuditLogger,
        run_id: str,
        *,
        filter: str = "all",
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """Pull pair findings (contradiction + numeric_short_circuit) and
        definition_divergent findings for the run, hydrate doc labels, and
        flatten to the shape ``cc_findings.html`` and the CSV export consume
        (the latter also reads the assertion-text and rationale keys).

        Returns ``(filtered_findings, counts)`` where ``counts`` has the
        per-filter totals (all/open/confirmed/false_positive/dismissed)
        across the unfiltered finding set so the filter chips can render
        accurate totals regardless of which filter is active.
        """
        raw_pair = [
            f
            for verdict in _PAIR_FINDING_VERDICTS
            for f in audit.iter_findings(run_id=run_id, verdict=verdict)
        ]
        raw_def = [
            f
            for verdict in _DEFINITION_VERDICTS
            for f in audit.iter_findings(
                run_id=run_id,
                verdict=verdict,
                detector_type="definition_inconsistency",
            )
        ]
        # Detector-type per raw row: pair findings (contradiction or
        # numeric_short_circuit) all post against detector_type="contradiction"
        # in the verdicts table; definition_divergent posts against
        # "definition_inconsistency".
        raw_with_dt: list[tuple[Any, str]] = [(r, "contradiction") for r in raw_pair] + [
            (r, "definition_inconsistency") for r in raw_def
        ]
        assertion_ids = [
            aid for raw, _dt in raw_with_dt for aid in (raw.assertion_a_id, raw.assertion_b_id)
        ]
        assertions = store.get_assertions_bulk(assertion_ids)
        doc_ids = list({a.doc_id for a in assertions.values()})
        documents = store.get_documents_bulk(doc_ids)

        keys = [
            (":".join(sorted([raw.assertion_a_id, raw.assertion_b_id])), dt)
            for raw, dt in raw_with_dt
        ]
        reviewer_verdicts = audit.get_reviewer_verdicts_bulk(keys)  # type: ignore[arg-type]

        out: list[dict[str, Any]] = []
        for raw, detector_type in raw_with_dt:
            a = assertions.get(raw.assertion_a_id)
            b = assertions.get(raw.assertion_b_id)
            if a is None or b is None:
                continue
            doc_a_label = _document_label(documents.get(a.doc_id), a.doc_id)
            doc_b_label = _document_label(documents.get(b.doc_id), b.doc_id)
            rationale_first = (raw.judge_rationale or "").splitlines()[:1]
            if rationale_first:
                label = rationale_first[0]
            else:
                label = (
                    f"{doc_a_label}: {_truncate(a.assertion_text, 140)} ↔ "
                    f"{doc_b_label}: {_truncate(b.assertion_text, 140)}"
                )
            pair_key = ":".join(sorted([raw.assertion_a_id, raw.assertion_b_id]))
            rv = reviewer_verdicts.get((pair_key, detector_type))
            reviewer_verdict = rv.verdict if rv is not None else None
            out.append(
                {
                    "finding_id": raw.finding_id,
                    "verdict": raw.judge_verdict or "uncertain",
                    "label_or_quote": label,
                    "pair_key": pair_key,
                    "detector_type": detector_type,
                    "reviewer_verdict": reviewer_verdict,
                    "reviewer_label": VERDICT_LABELS.get(reviewer_verdict)
                    if reviewer_verdict is not None
                    else None,
                    "assertion_a_text": a.assertion_text,
                    "assertion_b_text": b.assertion_text,
                    "doc_a_label": doc_a_label,
                    "doc_b_label": doc_b_label,
                    "judge_rationale": raw.judge_rationale,
                }
            )
        out.sort(key=lambda f: (f["doc_a_label"], f["doc_b_label"], f["finding_id"]))

        # Compute counts BEFORE filtering so chips show real totals.
        counts: dict[str, int] = {
            "all": len(out),
            "open": sum(1 for f in out if f["reviewer_verdict"] is None),
            "confirmed": sum(1 for f in out if f["reviewer_verdict"] == "confirmed"),
            "false_positive": sum(1 for f in out if f["reviewer_verdict"] == "false_positive"),
            "dismissed": sum(1 for f in out if f["reviewer_verdict"] == "dismissed"),
        }

        if filter == "open":
            filtered = [f for f in out if f["reviewer_verdict"] is None]
        elif filter == "confirmed":
            filtered = [f for f in out if f["reviewer_verdict"] == "confirmed"]
        elif filter == "false_positive":
            filtered = [f for f in out if f["reviewer_verdict"] == "false_positive"]
        elif filter == "dismissed":
            filtered = [f for f in out if f["reviewer_verdict"] == "dismissed"]
        else:
            filtered = out

        return filtered, counts

    def _compute_run_cost(run: Any, audit: AuditLogger) -> float:
        """Upper-bound spend estimate for a run.

        Schema has no measured ``spent_usd`` column (Phase 5 caveat in
        ADR-0017), so multiply the count of judge calls (pair + definition)
        by the provider's per-call HIGH bound. Same formula ADR-0016 uses
        for the pre-flight ceiling gate; explicitly labelled an estimate
        in the rendered gauge.

        Definition-judge calls aren't stored on ``pipeline_runs`` directly,
        so they're counted by querying the findings table for this run —
        same source ``_live_counters`` uses.
        """
        _low, per_call_high = default_per_call_costs(config.judge_provider)
        n_pairs = int(getattr(run, "n_pairs_judged", 0) or 0)
        n_def = sum(
            1
            for _ in audit.iter_findings(
                run_id=run.run_id, detector_type="definition_inconsistency"
            )
        )
        return (n_pairs + n_def) * per_call_high

    def _shell_context(
        store: AssertionStore,
        audit: AuditLogger,
        active_corpus_id: str | None,
        *,
        filter: str = "all",
    ) -> dict[str, Any]:
        corpora = _list_corpora_with_counts(store)
        resolved_id = _pick_active_corpus_id(store, corpora, active_corpus_id)
        active_corpus = next((c for c in corpora if c["corpus_id"] == resolved_id), None)
        last_run: dict[str, Any] | None = None
        findings: list[dict[str, Any]] = []
        counts: dict[str, int] = {
            "all": 0,
            "open": 0,
            "confirmed": 0,
            "false_positive": 0,
            "dismissed": 0,
        }
        spent_usd: float | None = None
        if resolved_id is not None:
            last_run = _most_recent_run_for_corpus(store, resolved_id)
            if last_run is not None:
                findings, counts = _collect_findings_for_run(
                    store, audit, last_run["run_id"], filter=filter
                )
                run_obj = audit.get_run(last_run["run_id"])
                if run_obj is not None:
                    spent_usd = _compute_run_cost(run_obj, audit)
        return {
            "corpora": corpora,
            "active_corpus_id": resolved_id,
            "active_corpus": active_corpus,
            "last_run": last_run,
            "findings": findings,
            "filter": filter,
            "counts": counts,
            "spent_usd": spent_usd,
            "max_cost": config.max_cost_usd,
        }

    def _render_single_page_shell(
        request: Request, *, active_corpus_id: str | None, filter: str = "all"
    ) -> HTMLResponse:
        store, audit = _open_audit()
        try:
            ctx = _shell_context(store, audit, active_corpus_id, filter=filter)
        finally:
            store.close()
        return templates.TemplateResponse(request, "cc_single.html", ctx)

    @app.get("/corpora/sidebar", response_class=HTMLResponse)
    def corpora_sidebar(request: Request, active: str | None = Query(default=None)) -> HTMLResponse:
        """Sidebar fragment used by the ``corpus-created`` / ``run-started`` triggers.

        Returns the ``cc_sidebar.html`` partial — corpora list + new-corpus
        button — without the surrounding ``<aside>`` so the caller can
        ``hx-swap="innerHTML"`` into the existing sidebar shell. Honors
        ``?active=<corpus_id>`` so a just-created corpus row gets the
        active-row highlight on refresh.
        """
        store, _audit = _open_audit()
        try:
            corpora = _list_corpora_with_counts(store)
            # Honour ?active=<id> when valid; otherwise fall back to the same
            # picker the full-page shell uses so a trigger-driven refresh
            # (corpus-created / run-started) keeps a sensible row highlighted
            # instead of clearing it.
            active_corpus_id = _pick_active_corpus_id(store, corpora, active)
        finally:
            store.close()
        return templates.TemplateResponse(
            request,
            "cc_sidebar.html",
            {"corpora": corpora, "active_corpus_id": active_corpus_id},
        )

    @app.get("/corpora/{corpus_id}/cost-gauge", response_class=HTMLResponse)
    def corpora_cost_gauge(request: Request, corpus_id: str) -> HTMLResponse:
        """Header cost-gauge fragment, refetched on the ``run-started`` trigger.

        The gauge gates its SSE on the active corpus having a live run (see
        ``cc_cost_gauge.html``) — that is the fix for the idle EventSource
        reconnect flood. Because the gating is server-rendered, the gauge
        re-renders on ``run-started`` to open its progress stream without a
        full page reload; on completion the stream parks reconnection via the
        ``retry:`` directive (the bundled htmx-sse extension has no
        ``sse-close``), so the wrapper need not refetch until the next run or
        page load. This endpoint returns that wrapper.
        """
        store, audit = _open_audit()
        try:
            corpora = _list_corpora_with_counts(store)
            active_corpus = next((c for c in corpora if c["corpus_id"] == corpus_id), None)
            spent_usd: float | None = None
            if active_corpus is not None:
                last_run = _most_recent_run_for_corpus(store, corpus_id)
                if last_run is not None:
                    run_obj = audit.get_run(last_run["run_id"])
                    if run_obj is not None:
                        spent_usd = _compute_run_cost(run_obj, audit)
        finally:
            store.close()
        return templates.TemplateResponse(
            request,
            "cc_cost_gauge.html",
            {
                "active_corpus_id": corpus_id if active_corpus is not None else None,
                "active_corpus": active_corpus,
                "spent_usd": spent_usd,
                "max_cost": config.max_cost_usd,
            },
        )

    @app.get("/corpora/new/modal", response_class=HTMLResponse)
    def corpora_new_modal(request: Request) -> HTMLResponse:
        """Modal fragment for creating a new corpus + ingesting files."""
        return templates.TemplateResponse(
            request,
            "cc_new_corpus_modal.html",
            {
                "allowed_extensions": sorted(_ALLOWED_EXTENSIONS),
                "success": False,
                "error": None,
                "corpus_name": "",
                "judge_provider": "moonshot",
            },
        )

    def _render_new_corpus_modal(
        request: Request,
        *,
        success: bool,
        error: str | None,
        status_code: int,
        corpus_name: str = "",
        judge_provider: str = "moonshot",
        corpus_id: str | None = None,
        n_assertions: int = 0,
        n_files: int = 0,
        ingest_started: bool = False,
        hx_trigger: str | None = None,
    ) -> HTMLResponse:
        response = templates.TemplateResponse(
            request,
            "cc_new_corpus_modal.html",
            {
                "allowed_extensions": sorted(_ALLOWED_EXTENSIONS),
                "success": success,
                "error": error,
                "corpus_name": corpus_name,
                "judge_provider": judge_provider,
                "corpus_id": corpus_id,
                "n_assertions": n_assertions,
                "n_files": n_files,
                "ingest_started": ingest_started,
            },
            status_code=status_code,
        )
        if hx_trigger:
            response.headers["HX-Trigger"] = hx_trigger
        return response

    def _render_add_files_modal(
        request: Request,
        *,
        corpus_id: str,
        corpus_name: str,
        success: bool,
        error: str | None,
        status_code: int,
        n_files: int = 0,
        hx_trigger: str | None = None,
    ) -> HTMLResponse:
        response = templates.TemplateResponse(
            request,
            "cc_add_files_modal.html",
            {
                "allowed_extensions": sorted(_ALLOWED_EXTENSIONS),
                "corpus_id": corpus_id,
                "corpus_name": corpus_name,
                "success": success,
                "error": error,
                "n_files": n_files,
            },
            status_code=status_code,
        )
        if hx_trigger:
            response.headers["HX-Trigger"] = hx_trigger
        return response

    def _render_rename_modal(
        request: Request,
        *,
        corpus_id: str,
        corpus_name: str,
        error: str | None = None,
        status_code: int = 200,
    ) -> HTMLResponse:
        return templates.TemplateResponse(
            request,
            "cc_rename_corpus_modal.html",
            {"corpus_id": corpus_id, "corpus_name": corpus_name, "error": error},
            status_code=status_code,
        )

    def _corpus_name_error(name: str) -> str | None:
        """Validate a corpus name (shared by create + rename). None == ok."""
        if not name or len(name) > 80:
            return "Corpus name must be 1-80 characters."
        if any(c in name for c in set(r'\/:"*?<>|')):
            return 'Corpus name contains invalid characters: \\ / : " * ? < > |'
        return None

    async def _save_uploaded_files(upload_files: list[UploadFile]) -> tuple[Path, list[Path]]:
        """Save uploads to a fresh staging dir, enforcing the per-request caps.

        Shared by ``POST /corpora/new`` and ``POST /corpora/{id}/add``. Raises
        ``HTTPException`` (400/413) on a bad type or cap violation, cleaning up
        its own staging dir first; the caller handles any corpus-level rollback.
        """
        upload_id = _generate_upload_id()
        upload_dir = config.data_dir / "uploads" / upload_id
        upload_dir.mkdir(parents=True, exist_ok=False)
        saved: list[Path] = []
        try:
            if len(upload_files) > MAX_UPLOAD_FILES:
                raise HTTPException(
                    status_code=413,
                    detail=f"Too many files (max {MAX_UPLOAD_FILES} per request)",
                )
            total_bytes = 0
            for file in upload_files:
                filename = _require_filename(file)
                ext = Path(filename).suffix.lower()
                if not ext:
                    raise HTTPException(
                        status_code=400,
                        detail="File has no extension; expected .txt, .md, .pdf, or .docx",
                    )
                if ext not in _ALLOWED_EXTENSIONS:
                    raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext!r}")
                content = await file.read(MAX_UPLOAD_BYTES + 1)
                if len(content) > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="File too large (max 100 MB)")
                total_bytes += len(content)
                if total_bytes > MAX_UPLOAD_TOTAL_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"Upload too large (max {MAX_UPLOAD_TOTAL_BYTES // (1024 * 1024)} "
                            "MB total per request)"
                        ),
                    )
                target = upload_dir / Path(filename).name
                target.write_bytes(content)
                saved.append(target)
        except HTTPException:
            shutil.rmtree(upload_dir, ignore_errors=True)
            raise
        return upload_dir, saved

    def _begin_ingest_job(corpus_id: str, saved: list[Path]) -> str:
        """Create a pending ingest run row and return its id (ADR-0019).

        The caller queues ``_ingest_in_background`` with the staged ``upload_dir``;
        this helper only owns the run-row creation.
        """
        ingest_store, ingest_audit = _open_audit()
        try:
            run_id = ingest_audit.begin_run(
                run_status="pending",
                corpus_id=corpus_id,
                run_kind="ingest",
                n_files_total=len(saved),
            )
        finally:
            ingest_store.close()
        return run_id

    @app.post("/corpora/new", response_class=HTMLResponse)
    async def post_corpora_new(
        request: Request,
        background_tasks: BackgroundTasks,
        corpus_name: str = Form(...),
        judge_provider: str = Form("moonshot"),
        files: list[UploadFile] | None = None,
    ) -> HTMLResponse:
        """Create a corpus row and optionally ingest uploaded files.

        Wraps the existing corpus-creation + upload-ingest plumbing so the
        ADR-0017 New Corpus modal can do both in one round-trip. Empty file
        list is valid — empty corpora are a supported state.

        On success returns the modal in its success state with an
        ``HX-Trigger: corpus-created`` header so the sidebar refreshes.
        """
        corpus_name = (corpus_name or "").strip()
        provider = (judge_provider or "").strip()

        name_error = _corpus_name_error(corpus_name)
        if name_error is not None:
            return _render_new_corpus_modal(
                request,
                success=False,
                error=name_error,
                status_code=400,
                corpus_name=corpus_name,
                judge_provider=provider or "moonshot",
            )
        if provider not in {"moonshot", "anthropic"}:
            return _render_new_corpus_modal(
                request,
                success=False,
                error="Judge provider must be 'moonshot' or 'anthropic'.",
                status_code=400,
                corpus_name=corpus_name,
                judge_provider="moonshot",
            )

        # Derive the path from a freshly minted id, never the raw name: the
        # name validator above lets ".." and bare dot-names through, so a
        # name-based path could escape data_dir/corpora.
        corpus_id = uuid.uuid4().hex
        corpora_root = (config.data_dir / "corpora").resolve()
        corpus_path = config.data_dir / "corpora" / corpus_id
        if not corpus_path.resolve().is_relative_to(corpora_root):
            return _render_new_corpus_modal(
                request,
                success=False,
                error="Could not derive a safe corpus path.",
                status_code=400,
                corpus_name=corpus_name,
                judge_provider=provider,
            )

        store = AssertionStore(config.db_path)
        store.migrate()
        duplicate = False
        try:
            existing = store._conn.execute(
                "SELECT 1 FROM corpora WHERE corpus_name = ?", (corpus_name,)
            ).fetchone()
            if existing is not None:
                duplicate = True
            else:
                # The SELECT above is a UX fast-path; the IntegrityError catch is
                # the real guard against a concurrent duplicate name racing past it.
                try:
                    store.create_corpus(corpus_id, corpus_name, str(corpus_path), provider)
                except sqlite3.IntegrityError:
                    duplicate = True
        finally:
            store.close()
        if duplicate:
            return _render_new_corpus_modal(
                request,
                success=False,
                error=f"Corpus '{corpus_name}' already exists.",
                status_code=409,
                corpus_name=corpus_name,
                judge_provider=provider,
            )

        upload_files = [f for f in (files or []) if f and f.filename]

        if not upload_files:
            return _render_new_corpus_modal(
                request,
                success=True,
                error=None,
                status_code=200,
                corpus_name=corpus_name,
                judge_provider=provider,
                corpus_id=corpus_id,
                n_assertions=0,
                n_files=0,
                hx_trigger="corpus-created",
            )

        try:
            upload_dir, saved = await _save_uploaded_files(upload_files)
        except HTTPException as exc:
            # Roll back the corpus row created above so the user can retry the
            # same name; otherwise this empty ghost row would 409 every future
            # attempt. (_save_uploaded_files already removed its staging dir.)
            rollback_store = AssertionStore(config.db_path)
            rollback_store.migrate()
            try:
                rollback_store.delete_corpus(corpus_id)
            finally:
                rollback_store.close()
            return _render_new_corpus_modal(
                request,
                success=False,
                error=f"Upload rejected: {exc.detail}",
                status_code=exc.status_code,
                corpus_name=corpus_name,
                judge_provider=provider,
            )

        # Ingest is offloaded to a background task (ADR-0019) so the heavy
        # loader/OCR/extraction work never blocks the event loop. The corpus row
        # already exists, so the sidebar shows it immediately with a live
        # progress bar fed by the same per-corpus SSE channel the check uses.
        ingest_run_id = _begin_ingest_job(corpus_id, saved)
        background_tasks.add_task(
            _ingest_in_background, ingest_run_id, corpus_id, saved, upload_dir
        )

        _log.info(
            "New corpus '%s' (%s): %d files queued for ingest (run %s)",
            corpus_name,
            corpus_id,
            len(saved),
            ingest_run_id,
        )
        return _render_new_corpus_modal(
            request,
            success=True,
            error=None,
            status_code=200,
            corpus_name=corpus_name,
            judge_provider=provider,
            corpus_id=corpus_id,
            n_files=len(saved),
            ingest_started=True,
            hx_trigger="corpus-created",
        )

    @app.post("/corpora/{corpus_id}/delete")
    def post_corpora_delete(corpus_id: str) -> Response:
        """Delete a corpus and everything under it (ADR-0019).

        This is the escape hatch for the "keep the corpus on a failed ingest"
        behavior: a failed/empty corpus would otherwise 409 the same name on
        every retry with no way to clear it. ``delete_corpus`` cascades to
        documents / runs / findings; orphaned FAISS vectors are harmless (the
        index is a derived view, rebuildable from SQLite). Returns an
        ``HX-Redirect`` so the client reloads onto the default corpus rather
        than swapping a fragment for a resource that no longer exists.
        """
        store, _audit = _open_audit()
        try:
            row = store._conn.execute(
                "SELECT 1 FROM corpora WHERE corpus_id = ?", (corpus_id,)
            ).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail=f"corpus_id {corpus_id!r} not found")
            store.delete_corpus(corpus_id)
        finally:
            store.close()
        _log.info("Deleted corpus %s", corpus_id)
        response = Response(status_code=200)
        response.headers["HX-Redirect"] = "/"
        return response

    @app.get("/corpora/{corpus_id}/add-files/modal", response_class=HTMLResponse)
    def corpora_add_files_modal(request: Request, corpus_id: str) -> HTMLResponse:
        store, _audit = _open_audit()
        try:
            corpus_name = _corpus_name_or_404(store, corpus_id)
        finally:
            store.close()
        return _render_add_files_modal(
            request,
            corpus_id=corpus_id,
            corpus_name=corpus_name,
            success=False,
            error=None,
            status_code=200,
        )

    @app.post("/corpora/{corpus_id}/add", response_class=HTMLResponse)
    async def post_corpora_add(
        request: Request,
        background_tasks: BackgroundTasks,
        corpus_id: str,
        files: list[UploadFile] | None = None,
    ) -> HTMLResponse:
        """Ingest more files into an existing corpus, reusing the background
        ingest job (ADR-0019). Blocks while another run/ingest is in flight."""
        store, _audit = _open_audit()
        try:
            corpus_name = _corpus_name_or_404(store, corpus_id)
            active = store._conn.execute(
                "SELECT run_kind FROM pipeline_runs "
                "WHERE corpus_id = ? AND run_status IN ('pending', 'running') LIMIT 1",
                (corpus_id,),
            ).fetchone()
        finally:
            store.close()
        if active is not None:
            busy = "ingest" if active[0] == "ingest" else "run"
            return _render_add_files_modal(
                request,
                corpus_id=corpus_id,
                corpus_name=corpus_name,
                success=False,
                error=f"A {busy} is already in progress on this corpus. Wait for it to finish.",
                status_code=409,
            )

        upload_files = [f for f in (files or []) if f and f.filename]
        if not upload_files:
            return _render_add_files_modal(
                request,
                corpus_id=corpus_id,
                corpus_name=corpus_name,
                success=False,
                error="Select at least one file to add.",
                status_code=400,
            )
        try:
            upload_dir, saved = await _save_uploaded_files(upload_files)
        except HTTPException as exc:
            return _render_add_files_modal(
                request,
                corpus_id=corpus_id,
                corpus_name=corpus_name,
                success=False,
                error=f"Upload rejected: {exc.detail}",
                status_code=exc.status_code,
            )

        run_id = _begin_ingest_job(corpus_id, saved)
        background_tasks.add_task(_ingest_in_background, run_id, corpus_id, saved, upload_dir)
        _log.info("Corpus %s: %d files queued for ingest (run %s)", corpus_id, len(saved), run_id)
        return _render_add_files_modal(
            request,
            corpus_id=corpus_id,
            corpus_name=corpus_name,
            success=True,
            error=None,
            status_code=200,
            n_files=len(saved),
            hx_trigger="corpus-created",
        )

    @app.get("/corpora/{corpus_id}/rename/modal", response_class=HTMLResponse)
    def corpora_rename_modal(request: Request, corpus_id: str) -> HTMLResponse:
        store, _audit = _open_audit()
        try:
            corpus_name = _corpus_name_or_404(store, corpus_id)
        finally:
            store.close()
        return _render_rename_modal(request, corpus_id=corpus_id, corpus_name=corpus_name)

    @app.post("/corpora/{corpus_id}/rename", response_class=HTMLResponse)
    def post_corpora_rename(
        request: Request, corpus_id: str, new_name: str = Form(...)
    ) -> Response:
        """Rename a corpus. HX-Redirect on success so the sidebar + title refresh."""
        new_name = (new_name or "").strip()
        name_error = _corpus_name_error(new_name)
        store, _audit = _open_audit()
        try:
            current = _corpus_name_or_404(store, corpus_id)
            if name_error is not None:
                return _render_rename_modal(
                    request,
                    corpus_id=corpus_id,
                    corpus_name=current,
                    error=name_error,
                    status_code=400,
                )
            # A no-op same-name rename falls through to the redirect below so the
            # modal closes cleanly rather than sitting open with no feedback.
            if new_name != current:
                try:
                    with store._conn:
                        store._conn.execute(
                            "UPDATE corpora SET corpus_name = ? WHERE corpus_id = ?",
                            (new_name, corpus_id),
                        )
                except sqlite3.IntegrityError:
                    return _render_rename_modal(
                        request,
                        corpus_id=corpus_id,
                        corpus_name=current,
                        error=f"Corpus '{new_name}' already exists.",
                        status_code=409,
                    )
                _log.info("Renamed corpus %s to %r", corpus_id, new_name)
        finally:
            store.close()
        response = Response(status_code=200)
        response.headers["HX-Redirect"] = f"/?corpus={corpus_id}"
        return response

    @app.get("/corpora/{corpus_id}/findings", response_class=HTMLResponse)
    def corpora_findings(
        request: Request,
        corpus_id: str,
        filter: str = "all",
    ) -> HTMLResponse:
        """Main-pane fragment for an HTMX swap from the sidebar.

        Returns only the ``cc_findings.html`` body — no ``<html>`` / ``<head>``
        wrapper — because the caller targets ``#cc-main`` with
        ``hx-swap="innerHTML"``.

        404s on unknown ``corpus_id``: the path parameter is the resource
        identity, so silently falling through to another corpus would hand
        callers (stale HTMX links after a corpus deletion) a 200 with the
        wrong data. The shell route ``GET /?corpus=<id>`` is more
        forgiving — there ``corpus`` is a query hint, not the identity.
        """
        if filter not in {"all", "open", "confirmed", "false_positive", "dismissed"}:
            filter = "all"
        store, audit = _open_audit()
        try:
            row = store._conn.execute(
                "SELECT 1 FROM corpora WHERE corpus_id = ?", (corpus_id,)
            ).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail=f"corpus_id {corpus_id!r} not found")
            ctx = _shell_context(store, audit, corpus_id, filter=filter)
        finally:
            store.close()
        return templates.TemplateResponse(request, "cc_findings.html", ctx)

    @app.get("/corpora/{corpus_id}/chips", response_class=HTMLResponse)
    def corpora_chips(
        request: Request,
        corpus_id: str,
        filter: str = "all",
    ) -> HTMLResponse:
        """Filter-chip bar fragment, re-fetched on the ``verdict-changed``
        event so per-filter counts stay live after an inline verdict without
        re-fetching the whole findings list. Recomputes counts from the
        corpus's latest run; 404s on unknown ``corpus_id`` like the findings
        route does.
        """
        if filter not in {"all", "open", "confirmed", "false_positive", "dismissed"}:
            filter = "all"
        store, audit = _open_audit()
        try:
            row = store._conn.execute(
                "SELECT 1 FROM corpora WHERE corpus_id = ?", (corpus_id,)
            ).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail=f"corpus_id {corpus_id!r} not found")
            counts: dict[str, int] = {
                "all": 0,
                "open": 0,
                "confirmed": 0,
                "false_positive": 0,
                "dismissed": 0,
            }
            last_run = _most_recent_run_for_corpus(store, corpus_id)
            if last_run is not None:
                _findings, counts = _collect_findings_for_run(
                    store, audit, last_run["run_id"], filter=filter
                )
        finally:
            store.close()
        return templates.TemplateResponse(
            request,
            "cc__filter_chips.html",
            {"active_corpus_id": corpus_id, "filter": filter, "counts": counts},
        )

    @app.get("/corpora/{corpus_id}/findings.csv")
    def corpora_findings_csv(
        request: Request,
        corpus_id: str,
        filter: str = "all",
    ) -> Response:
        """Download the on-screen findings as CSV (closes the ADR-0017 deferred CSV-export gap).

        Exports the active corpus's LATEST run honoring the active filter
        chip, so the file matches exactly what the findings pane shows. A
        corpus with no run / no findings yields a valid header-only CSV.
        """
        if filter not in {"all", "open", "confirmed", "false_positive", "dismissed"}:
            filter = "all"
        store, audit = _open_audit()
        try:
            row = store._conn.execute(
                "SELECT corpus_name FROM corpora WHERE corpus_id = ?", (corpus_id,)
            ).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail=f"corpus_id {corpus_id!r} not found")
            corpus_name = str(row[0])
            last_run = _most_recent_run_for_corpus(store, corpus_id)
            findings: list[dict[str, Any]] = []
            if last_run is not None:
                findings, _counts = _collect_findings_for_run(
                    store, audit, last_run["run_id"], filter=filter
                )
        finally:
            store.close()

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "finding_type",
                "judge_verdict",
                "reviewer_verdict",
                "doc_a",
                "assertion_a",
                "doc_b",
                "assertion_b",
                "rationale",
            ]
        )
        for f in findings:
            writer.writerow(
                [
                    f["detector_type"],
                    f["verdict"],
                    f["reviewer_verdict"] or "",
                    f["doc_a_label"],
                    f["assertion_a_text"],
                    f["doc_b_label"],
                    f["assertion_b_text"],
                    f["judge_rationale"] or "",
                ]
            )
        slug = _filename_slug(corpus_name, fallback=corpus_id)
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{slug}-findings-{filter}.csv"'},
        )

    def _corpus_assertions_for_export(
        corpus_id: str,
    ) -> tuple[list[Any], dict[str, Any], str]:
        """Load every assertion for a corpus + its documents + name (404 on unknown)."""
        store, _audit = _open_audit()
        try:
            row = store._conn.execute(
                "SELECT corpus_name FROM corpora WHERE corpus_id = ?", (corpus_id,)
            ).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail=f"corpus_id {corpus_id!r} not found")
            corpus_name = str(row[0])
            assertions = list(store.iter_assertions(corpus_id=corpus_id))
            # Dedupe doc_ids: many assertions share a document, and the bulk
            # lookup binds one SQL parameter per id (would hit SQLite's variable
            # limit on a very large corpus otherwise).
            documents = store.get_documents_bulk(list({a.doc_id for a in assertions}))
        finally:
            store.close()
        return assertions, documents, corpus_name

    @app.get("/corpora/{corpus_id}/assertions.csv")
    def corpora_assertions_csv(corpus_id: str) -> Response:
        """Download every extracted assertion for the corpus as CSV (for analysis)."""
        assertions, documents, corpus_name = _corpus_assertions_for_export(corpus_id)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            ["assertion_id", "document", "kind", "term", "text", "char_start", "char_end"]
        )
        for a in assertions:
            writer.writerow(
                [
                    a.assertion_id,
                    _document_label(documents.get(a.doc_id), a.doc_id),
                    a.kind,
                    a.term or "",
                    a.assertion_text,
                    a.char_start if a.char_start is not None else "",
                    a.char_end if a.char_end is not None else "",
                ]
            )
        slug = _filename_slug(corpus_name, fallback=corpus_id)
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{slug}-assertions.csv"'},
        )

    @app.get("/corpora/{corpus_id}/definitions.csv")
    def corpora_definitions_csv(corpus_id: str) -> Response:
        """Download the corpus's extracted term→definition pairs as CSV (for analysis).

        This is the definition *assertions* (``kind == 'definition'``), distinct
        from the definition-inconsistency *findings* already in findings.csv.
        """
        assertions, documents, corpus_name = _corpus_assertions_for_export(corpus_id)
        definitions = [a for a in assertions if a.kind == "definition"]
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["assertion_id", "document", "term", "definition"])
        for a in definitions:
            writer.writerow(
                [
                    a.assertion_id,
                    _document_label(documents.get(a.doc_id), a.doc_id),
                    a.term or "",
                    a.definition_text or a.assertion_text,
                ]
            )
        slug = _filename_slug(corpus_name, fallback=corpus_id)
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{slug}-definitions.csv"'},
        )

    # --- ADR-0017 Phase 3: Run Check modal + per-corpus SSE progress ------

    def _corpus_name_or_404(store: AssertionStore, corpus_id: str) -> str:
        row = store._conn.execute(
            "SELECT corpus_name FROM corpora WHERE corpus_id = ?", (corpus_id,)
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail=f"corpus_id {corpus_id!r} not found")
        return str(row[0])

    def _render_new_run_modal(
        request: Request,
        *,
        corpus_id: str,
        corpus_name: str,
        success: bool,
        error: str | None,
        status_code: int,
        pairwise: str = "",
        no_definitions: bool = False,
        deep: bool = False,
        max_cost: float | None = None,
        run_id: str | None = None,
        show_clear_run: bool = False,
        active_run_kind: str | None = None,
        hx_trigger: str | None = None,
    ) -> HTMLResponse:
        response = templates.TemplateResponse(
            request,
            "cc_new_run_modal.html",
            {
                "corpus_id": corpus_id,
                "corpus_name": corpus_name,
                "config_pairwise_enabled": config.pairwise_enabled,
                "success": success,
                "error": error,
                "pairwise": pairwise,
                "no_definitions": no_definitions,
                "deep": deep,
                "max_cost": max_cost,
                "run_id_short": (run_id[:8] if run_id else None),
                "show_clear_run": show_clear_run,
                "active_run_kind": active_run_kind,
            },
            status_code=status_code,
        )
        if hx_trigger:
            response.headers["HX-Trigger"] = hx_trigger
        return response

    @app.get("/corpora/{corpus_id}/run/modal", response_class=HTMLResponse)
    def corpora_run_modal(request: Request, corpus_id: str) -> HTMLResponse:
        """Render the per-corpus Run Check modal pre-filled with defaults."""
        store, _audit = _open_audit()
        try:
            corpus_name = _corpus_name_or_404(store, corpus_id)
        finally:
            store.close()
        return _render_new_run_modal(
            request,
            corpus_id=corpus_id,
            corpus_name=corpus_name,
            success=False,
            error=None,
            status_code=200,
        )

    @app.post("/corpora/{corpus_id}/run", response_class=HTMLResponse)
    def post_corpora_run(
        request: Request,
        corpus_id: str,
        background_tasks: BackgroundTasks,
        pairwise: str = Form(""),
        no_definitions: bool = Form(False),
        deep: bool = Form(False),
        max_cost: float | None = Form(None),
    ) -> HTMLResponse:
        """Begin a check run for ``corpus_id``.

        Mirrors ``POST /runs`` but scoped to the path-parameter corpus and
        with the ADR-0017 modal toggles (pairwise tri-state, no_definitions,
        max_cost) threaded through ``_run_check_in_background``.
        """
        pairwise = (pairwise or "").strip().lower()
        if pairwise not in {"", "true", "false"}:
            raise HTTPException(status_code=400, detail=f"unknown pairwise value {pairwise!r}")
        # Validate max_cost: CLI uses typer.Option(min=0); the web layer must
        # match. Negative or non-finite floats bypass the cost ceiling because
        # `model_copy(update=...)` skips Pydantic field validators on
        # frozen models, so the guard has to live here.
        if max_cost is not None and (not math.isfinite(max_cost) or max_cost < 0):
            raise HTTPException(
                status_code=422,
                detail="max_cost must be a finite non-negative number",
            )

        store, audit = _open_audit()
        try:
            corpus_name = _corpus_name_or_404(store, corpus_id)

            # Reject double-submit: if a run is already pending/running on
            # this corpus, return 409 before begin_run so we don't spawn
            # parallel background tasks racing on the same SQLite + FAISS.
            # The guard spans both run kinds (ADR-0019) — an in-flight ingest
            # also blocks a check — so tailor the message to what's running.
            existing_active = store._conn.execute(
                "SELECT run_kind FROM pipeline_runs "
                "WHERE corpus_id = ? AND run_status IN ('pending', 'running') LIMIT 1",
                (corpus_id,),
            ).fetchone()
            if existing_active is not None:
                busy_msg = (
                    "Corpus ingest is still in progress. Wait for it to finish "
                    "before running a check."
                    if existing_active[0] == "ingest"
                    else "A run is already in progress on this corpus. Wait for it to finish."
                )
                return _render_new_run_modal(
                    request,
                    corpus_id=corpus_id,
                    corpus_name=corpus_name,
                    success=False,
                    error=busy_msg,
                    status_code=409,
                    pairwise=pairwise,
                    no_definitions=no_definitions,
                    deep=deep,
                    max_cost=max_cost,
                    show_clear_run=True,
                    active_run_kind=existing_active[0],
                )

            pairwise_override: bool | None = None if pairwise == "" else (pairwise == "true")
            effective_pairwise = (
                pairwise_override if pairwise_override is not None else config.pairwise_enabled
            )
            if deep and not effective_pairwise:
                return _render_new_run_modal(
                    request,
                    corpus_id=corpus_id,
                    corpus_name=corpus_name,
                    success=False,
                    error=(
                        "'deep' (multi-party) requires the pairwise gate output. "
                        "Enable pairwise_enabled in the server config or do not "
                        "select 'deep'."
                    ),
                    status_code=400,
                    pairwise=pairwise,
                    no_definitions=no_definitions,
                    deep=deep,
                    max_cost=max_cost,
                )

            # ADR-0017 review: mirror the CLI's begin_run config dict
            # exactly so audit-log replay sees one shape regardless of
            # whether the run was started from `consistency-check check`
            # or the web Run Check modal. Aligned with the CLI `begin_run`
            # config in `cli/main.py`.
            run_id = audit.begin_run(
                config={
                    "embedder_model": config.embedder_model,
                    "nli_model": config.nli_model,
                    "judge_provider": config.judge_provider,
                    "judge_model": config.judge_model,
                    "nli_contradiction_threshold": config.nli_contradiction_threshold,
                    "gate_top_k": config.gate_top_k,
                    "gate_similarity_threshold": config.gate_similarity_threshold,
                    "enable_multi_party": deep,
                    "max_triangles_per_run": config.max_triangles_per_run,
                    "definitions_enabled": not no_definitions,
                    "pairwise_enabled": effective_pairwise,
                    "max_cost_usd": (max_cost if max_cost is not None else config.max_cost_usd),
                },
                run_status="pending",
                corpus_id=corpus_id,
            )
        finally:
            store.close()

        background_tasks.add_task(
            _run_check_in_background,
            run_id,
            deep,
            corpus_id,
            pairwise_override=pairwise_override,
            no_definitions=no_definitions,
            max_cost_override=max_cost,
        )

        return _render_new_run_modal(
            request,
            corpus_id=corpus_id,
            corpus_name=corpus_name,
            success=True,
            error=None,
            status_code=200,
            pairwise=pairwise,
            no_definitions=no_definitions,
            deep=deep,
            max_cost=max_cost,
            run_id=run_id,
            hx_trigger="run-started",
        )

    @app.post("/corpora/{corpus_id}/runs/clear", response_class=HTMLResponse)
    def post_corpora_runs_clear(request: Request, corpus_id: str) -> HTMLResponse:
        """Force-clear a stuck pending/running run so the corpus isn't blocked.

        A worker that crashes mid-run leaves its ``pipeline_runs`` row in a
        non-terminal state, and the double-submit guard then refuses every new
        run forever. This marks any active run on the corpus ``failed`` and
        re-renders the run form so the user can retry. Idempotent: clearing a
        corpus with no active run just returns the fresh form.
        """
        store, audit = _open_audit()
        try:
            corpus_name = _corpus_name_or_404(store, corpus_id)
            active = store._conn.execute(
                "SELECT run_id FROM pipeline_runs "
                "WHERE corpus_id = ? AND run_status IN ('pending', 'running')",
                (corpus_id,),
            ).fetchall()
            for (run_id,) in active:
                audit.update_run_status(
                    run_id, "failed", error_message="Cleared by user before completion."
                )
            if active:
                _log.info("Cleared %d stuck run(s) on corpus %s", len(active), corpus_id)
        finally:
            store.close()
        return _render_new_run_modal(
            request,
            corpus_id=corpus_id,
            corpus_name=corpus_name,
            success=False,
            error=None,
            status_code=200,
        )

    def _render_cost_gauge(snapshot: dict[str, Any] | None) -> str:
        """Render the inline cost gauge HTML for one SSE snapshot.

        Mirrors the cc__cost_gauge.html fragment but inline here so the SSE
        path doesn't have to round-trip through Jinja per tick. ``spent_usd``
        is the upper-bound estimate (judge calls * provider per-call high),
        explicitly labelled an estimate per ADR-0017 Phase 5.
        """
        max_cost = config.max_cost_usd
        if snapshot is None:
            return (
                'Cost: <span class="cc-cost-spent">--</span> / '
                '<span class="cc-cost-ceiling">--</span>'
            )
        _low, per_call_high = default_per_call_costs(config.judge_provider)
        n_pairs = int(snapshot.get("n_pairs_judged") or 0)
        n_def = int(snapshot.get("n_definition_pairs_judged") or 0)
        spent = (n_pairs + n_def) * per_call_high
        ceiling = (
            f'<span class="cc-cost-ceiling">${max_cost:.4f}</span>'
            if max_cost is not None
            else '<span class="cc-cost-ceiling">no limit</span>'
        )
        return f'Est. spent: <span class="cc-cost-spent">${spent:.4f}</span> / {ceiling}'

    def _render_progress_snapshot(snapshot: dict[str, Any]) -> str:
        """Render the inline progress bar HTML for one SSE snapshot.

        Server-side rendering keeps the sidebar JS-free: the htmx-sse
        extension just innerHTML-swaps whatever we emit.
        """
        status = snapshot.get("status") or "pending"
        modifier = ""
        if status == "done":
            modifier = " cc-progress-bar--done"
        elif status == "failed":
            modifier = " cc-progress-bar--failed"

        if snapshot.get("run_kind") == "ingest":
            label = _ingest_progress_label(snapshot, status)
            total = snapshot.get("n_files_total") or 0
            done = snapshot.get("n_files_done") or 0
            pct = (
                max(0, min(100, round(100 * done / total)))
                if total
                else (100 if status == "done" else 0)
            )
            return (
                f'<div class="cc-progress-label">{label}</div>'
                f'<div class="cc-progress-bar{modifier}">'
                f'<div class="cc-progress-bar__fill" style="width: {pct}%"></div>'
                "</div>"
            )

        gated = snapshot.get("n_pairs_gated") or 0
        judged = snapshot.get("n_pairs_judged") or 0
        findings = snapshot.get("n_findings") or 0
        pct = 0
        if gated and judged:
            pct = max(0, min(100, round(100 * judged / gated)))
        elif status == "done":
            pct = 100
        # Fall back to a safe literal — `status` flows from the SQLite
        # run_status column and is innerHTML'd by the sidebar; an unknown
        # value (future migration, manual DB write) must not become an
        # XSS sink. The autoescape applies to template renders, not to
        # raw HTML strings concatenated here.
        status_label = {
            "pending": "Queued",
            "running": "Running",
            "done": "Done",
            "failed": "Failed",
        }.get(status, "Unknown")
        return (
            '<div class="cc-progress-label">'
            f"{status_label} · {judged}/{gated} judged · {findings} findings"
            "</div>"
            f'<div class="cc-progress-bar{modifier}">'
            f'<div class="cc-progress-bar__fill" style="width: {pct}%"></div>'
            "</div>"
        )

    def _read_latest_run_snapshot(corpus_id: str) -> dict[str, Any] | None:
        """Open a short-lived store and return the most recent run snapshot.

        Each call uses its own connection so we don't hold a SQLite handle
        open inside the async generator across ``await asyncio.sleep``.
        Returns ``None`` when the corpus has no runs at all.
        """
        store, audit = _open_audit()
        try:
            row = store._conn.execute(
                "SELECT run_id FROM pipeline_runs WHERE corpus_id = ? "
                "ORDER BY started_at DESC, run_id DESC LIMIT 1",
                (corpus_id,),
            ).fetchone()
            if row is None:
                return None
            run = audit.get_run(str(row[0]))
            if run is None:
                return None
            counters = _live_counters(run, audit)
            return {
                "type": "snapshot",
                "run_id": run.run_id,
                "status": run.run_status,
                "run_kind": run.run_kind,
                "n_files_total": run.n_files_total,
                "n_files_done": run.n_files_done,
                "n_assertions": run.n_assertions,
                "notes": run.notes,
                "error_message": run.error_message,
                "n_pairs_gated": counters["n_pairs_gated"],
                "n_pairs_judged": counters["n_pairs_judged"],
                "n_findings": counters["n_findings"],
                "n_definition_pairs_judged": counters["n_definition_pairs_judged"],
                "started_at": counters["started_at"],
                "finished_at": counters["finished_at"],
            }
        finally:
            store.close()

    async def _progress_sse_generator(corpus_id: str) -> AsyncGenerator[str, None]:
        """Emit one snapshot per poll until the active run terminates.

        Wraps the body in try/except so a SQLite error mid-stream (lock
        contention, disk full) doesn't drop the connection silently and
        trigger an infinite EventSource reconnect loop on the client.
        """
        max_iter = PROGRESS_MAX_ITERATIONS
        poll_seconds = PROGRESS_POLL_SECONDS
        tail_seconds = PROGRESS_DONE_TAIL_SECONDS
        terminal_emits = 0
        # Cap the post-terminal tail by integer ticks of the poll interval so
        # the tests' poll_seconds=0 setting doesn't spin a busy loop.
        max_terminal_emits = max(1, round(tail_seconds / poll_seconds)) if poll_seconds > 0 else 1

        try:
            for _ in range(max_iter):
                snapshot = _read_latest_run_snapshot(corpus_id)
                if snapshot is None:
                    # No run yet, or corpus has none. Park reconnection and
                    # close — there is nothing to stream.
                    yield "data: " + _render_progress_snapshot({"status": "pending"}) + "\n\n"
                    yield PROGRESS_NO_RECONNECT_SSE
                    yield 'event: done\ndata: {"type":"done"}\n\n'
                    return

                payload = json.dumps(snapshot)
                progress_html = _render_progress_snapshot(snapshot)
                yield f"event: snapshot\ndata: {progress_html}\n\n"
                cost_html = _render_cost_gauge(snapshot)
                yield f"event: cost_update\ndata: {cost_html}\n\n"
                # Also expose the raw JSON payload as a debug-friendly default
                # event for downstream consumers (tests, future native JS).
                yield f"data: {payload}\n\n"

                if snapshot["status"] in {"done", "failed"}:
                    terminal_emits += 1
                    if terminal_emits >= max_terminal_emits:
                        # Run finished: park reconnection so the closed stream
                        # doesn't reconnect-loop until the row is re-rendered.
                        yield PROGRESS_NO_RECONNECT_SSE
                        yield 'event: done\ndata: {"type":"done"}\n\n'
                        return

                await asyncio.sleep(poll_seconds)
        except Exception as exc:
            _log.exception("SSE progress generator failed for corpus %s: %s", corpus_id, exc)
            # Emit an `error` event so the client knows the stream died for a
            # server-side reason, then park reconnection + close so it doesn't
            # loop on a persistent fault.
            yield 'event: error\ndata: {"type":"error","message":"server error"}\n\n'
            yield PROGRESS_NO_RECONNECT_SSE
            yield 'event: done\ndata: {"type":"done"}\n\n'
            return

        # Exhausted the iteration cap while the run was still active: let the
        # client reconnect (default retry) and keep watching. A later poll will
        # hit the idle/terminal path above and park reconnection then.
        yield 'event: done\ndata: {"type":"done"}\n\n'

    @app.get("/corpora/{corpus_id}/progress")
    async def corpora_progress(corpus_id: str) -> StreamingResponse:
        """Per-corpus SSE channel for run progress (ADR-0017 Phase 3).

        404s on unknown ``corpus_id`` rather than streaming an empty channel,
        so stale sidebar rows surface their bug instead of hanging silently.

        Declared ``async def`` so the inner ``asyncio.sleep`` inside the
        generator yields to the event loop instead of blocking a thread-pool
        worker on each poll tick.
        """
        store, _audit = _open_audit()
        try:
            _corpus_name_or_404(store, corpus_id)
        finally:
            store.close()
        return StreamingResponse(
            _progress_sse_generator(corpus_id),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )

    # --- ADR-0017 Phase 4: per-corpus slide-over drawers --------------------
    #
    # The drawer routes render the body templates (cc_assertions.html,
    # cc_definitions.html, cc_stats.html) by wrapping them in cc_drawer.html
    # via {% include body_template %}. Since Phase 6 deleted the legacy tab
    # shell, these templates are drawer-body fragments only.

    DRAWER_PAGE_SIZE = 25

    @app.get("/corpora/{corpus_id}/drawer/assertions", response_class=HTMLResponse)
    def drawer_assertions(request: Request, corpus_id: str, page: int = 1) -> HTMLResponse:
        store, _audit = _open_audit()
        try:
            _corpus_name_or_404(store, corpus_id)
            total = store.stats(corpus_id=corpus_id)["assertions"]
            pag = _pagination(page=page, total=total)
            offset = (pag["page"] - 1) * DRAWER_PAGE_SIZE
            page_assertions = list(
                store.iter_assertions(limit=DRAWER_PAGE_SIZE, offset=offset, corpus_id=corpus_id)
            )
            documents = store.get_documents_bulk([a.doc_id for a in page_assertions])
            rows = [
                {
                    "assertion_id": a.assertion_id,
                    "doc_label": _document_label(documents.get(a.doc_id), a.doc_id),
                    "text_preview": _truncate(a.assertion_text, 100),
                }
                for a in page_assertions
            ]
        finally:
            store.close()
        # PR #77 review fix: cc__pagination.html hardcodes
        # hx-target="#cc-tab-content", which is the legacy tab DOM and does
        # not exist inside the drawer. Without these overrides the Prev/Next
        # buttons silently no-op as soon as a corpus has > DRAWER_PAGE_SIZE
        # assertions. Pass the drawer-scoped URL + target so pagination
        # stays in-drawer.
        pagination_url = f"/corpora/{corpus_id}/drawer/assertions"
        return templates.TemplateResponse(
            request,
            "cc_drawer.html",
            {
                "title": "Statements",
                "body_template": "cc_assertions.html",
                "htmx": True,
                "active_tab": "assertions",
                "corpus_id": corpus_id,
                "assertions": rows,
                "pagination": pag,
                "pagination_url": pagination_url,
                "pagination_target": "#cc-drawer-region",
                "pagination_swap": "innerHTML",
            },
        )

    @app.get("/corpora/{corpus_id}/drawer/definitions", response_class=HTMLResponse)
    def drawer_definitions(
        request: Request,
        corpus_id: str,
        show_reviewed_definition_inconsistency: bool = False,
    ) -> HTMLResponse:
        store, audit = _open_audit()
        try:
            _corpus_name_or_404(store, corpus_id)
            # Scope to the most recent run for this corpus, not the global
            # most_recent_run() — otherwise the drawer for corpus A could show
            # definitions from a run on corpus B.
            row = store._conn.execute(
                "SELECT run_id FROM pipeline_runs WHERE corpus_id = ? "
                "ORDER BY started_at DESC, run_id DESC LIMIT 1",
                (corpus_id,),
            ).fetchone()
            run = audit.get_run(str(row[0])) if row is not None else None
            findings: list[dict[str, Any]] = []
            if run is not None:
                raw = list(
                    audit.iter_findings(
                        run_id=run.run_id,
                        verdict="definition_divergent",
                        detector_type="definition_inconsistency",
                    )
                )
                assertion_ids = [aid for r in raw for aid in (r.assertion_a_id, r.assertion_b_id)]
                assertions = store.get_assertions_bulk(assertion_ids)
                doc_ids = list({a.doc_id for a in assertions.values()})
                documents = store.get_documents_bulk(doc_ids)
                all_pair_keys = [
                    ":".join(sorted([r.assertion_a_id, r.assertion_b_id])) for r in raw
                ]
                reviewer_verdicts = audit.get_reviewer_verdicts_bulk(
                    [(pk, "definition_inconsistency") for pk in all_pair_keys]
                )
                for r in raw:
                    a = assertions.get(r.assertion_a_id)
                    b = assertions.get(r.assertion_b_id)
                    if a is None or b is None:
                        continue
                    pair_key = ":".join(sorted([r.assertion_a_id, r.assertion_b_id]))
                    rv = reviewer_verdicts.get((pair_key, "definition_inconsistency"))
                    if rv is not None and not show_reviewed_definition_inconsistency:
                        continue
                    reviewer_verdict = rv.verdict if rv is not None else None
                    findings.append(
                        {
                            "finding_id": r.finding_id,
                            "term": a.term or "",
                            "doc_a_label": _document_label(documents.get(a.doc_id), a.doc_id),
                            "doc_b_label": _document_label(documents.get(b.doc_id), b.doc_id),
                            "def_a_text": a.assertion_text,
                            "def_b_text": b.assertion_text,
                            "rationale": r.judge_rationale or "",
                            "pair_key": pair_key,
                            "reviewer_verdict": reviewer_verdict,
                            "reviewer_label": VERDICT_LABELS.get(reviewer_verdict)
                            if reviewer_verdict is not None
                            else None,
                        }
                    )
                findings.sort(key=lambda f: (f["term"].lower(), f["finding_id"]))
            # PR #77 review fix: the counter must agree with the per-corpus
            # findings list, but `count_reviewer_verdicts` is content-addressed
            # (one verdict spans corpora by design — see migration 0009) so a
            # corpus-scoped numerator would require joining via the findings
            # table. Until that join is added, suppress the counter inside the
            # drawer rather than show a mismatched ratio. The global definition
            # count is computed here via `_count_total_findings`.
            reviewed_count = None
            total_count = _count_total_findings(
                store, "definition_inconsistency", corpus_id=corpus_id
            )
        finally:
            store.close()
        # Override the Show-reviewed toggle's hx-get/hx-target so the
        # checkbox refreshes the drawer in-place instead of trying to
        # swap a #cc-tab-content element that only exists in the legacy
        # tab shell.
        drawer_url = f"/corpora/{corpus_id}/drawer/definitions"
        return templates.TemplateResponse(
            request,
            "cc_drawer.html",
            {
                "title": "Definitions",
                "body_template": "cc_definitions.html",
                "htmx": True,
                "active_tab": "definitions",
                "run": {"run_id": run.run_id} if run is not None else None,
                "findings": findings,
                "show_reviewed": show_reviewed_definition_inconsistency,
                "reviewed_count": reviewed_count,
                "total_count": total_count,
                "drawer_refresh_url": drawer_url,
                "drawer_refresh_target": "#cc-drawer-region",
                "drawer_refresh_swap": "innerHTML",
            },
        )

    @app.get("/corpora/{corpus_id}/drawer/stats", response_class=HTMLResponse)
    def drawer_stats(request: Request, corpus_id: str) -> HTMLResponse:
        store, audit = _open_audit()
        try:
            _corpus_name_or_404(store, corpus_id)
            # Per-corpus most-recent run, mirroring the query in
            # ``_read_latest_run_snapshot`` (the SSE generator's helper) so the
            # drawer and the sidebar agree on which run they're describing.
            row = store._conn.execute(
                "SELECT run_id FROM pipeline_runs WHERE corpus_id = ? "
                "ORDER BY started_at DESC, run_id DESC LIMIT 1",
                (corpus_id,),
            ).fetchone()
            run = audit.get_run(str(row[0])) if row is not None else None
            status = _infer_run_status(run)
            counters = _live_counters(run, audit) if run is not None else None
            banner = _corpus_banner_context(
                store,
                config,
                run_id=run.run_id if run is not None else None,
                corpus_id=corpus_id,
            )
        finally:
            store.close()
        return templates.TemplateResponse(
            request,
            "cc_drawer.html",
            {
                "title": "Stats",
                "body_template": "cc_stats.html",
                "htmx": True,
                "active_tab": "stats",
                "status": status,
                "counters": counters,
                **banner,
            },
        )

    @app.get("/", response_class=HTMLResponse)
    def index(
        request: Request,
        legacy: bool = False,
        corpus: str | None = None,
        filter: str = "all",
    ) -> Response:
        """Main page — the ADR-0017 single-page shell (now the default).

        ``?corpus=<id>`` selects which corpus the shell loads with and
        ``?filter=open|confirmed|...`` narrows the findings list. ``?legacy=1``
        is a tombstone for the deleted 7-tab UI and returns 410 Gone.
        """
        if legacy:
            return PlainTextResponse(_LEGACY_GONE_BODY, status_code=410)
        if filter not in {"all", "open", "confirmed", "false_positive", "dismissed"}:
            filter = "all"
        return _render_single_page_shell(request, active_corpus_id=corpus, filter=filter)

    PAGE_SIZE = 25

    def _pagination(*, page: int, total: int) -> dict[str, Any]:
        """Compute prev/next page numbers for a paginated table."""
        page = max(1, page)
        n_pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
        page = min(page, n_pages)
        return {
            "page": page,
            "n_pages": n_pages,
            "has_prev": page > 1,
            "has_next": page < n_pages,
            "prev": page - 1,
            "next": page + 1,
            "total": total,
            "page_size": PAGE_SIZE,
        }

    @app.get("/assertions/{assertion_id}", response_class=HTMLResponse)
    def assertion_detail(request: Request, assertion_id: str) -> HTMLResponse:
        store, _audit = _open_audit()
        try:
            a = store.get_assertion(assertion_id)
            if a is None:
                raise HTTPException(status_code=404, detail=f"assertion {assertion_id} not found")
            doc = store.get_document(a.doc_id)
            context = {
                "assertion": {
                    "assertion_id": a.assertion_id,
                    "assertion_text": a.assertion_text,
                    "doc_id": a.doc_id,
                    "doc_label": _document_label(doc, a.doc_id),
                    "chunk_id": a.chunk_id,
                    "char_start": a.char_start,
                    "char_end": a.char_end,
                    "char_span": (
                        f"{a.char_start}:{a.char_end}"
                        if a.char_start is not None and a.char_end is not None
                        else None
                    ),
                },
            }
        finally:
            store.close()
        return templates.TemplateResponse(request, "cc__assertion_detail.html", context)

    def _ingest_in_background(
        run_id: str,
        corpus_id: str,
        paths: list[Path],
        upload_dir: Path,
    ) -> None:
        """Run upload ingest off the event loop, streaming progress (ADR-0019).

        Mirrors :func:`_run_check_in_background`: opens its own thread-local
        stores, marks the ingest run ``running``, ingests file-by-file (bumping
        the live counters the sidebar SSE polls), then finalises ``done`` —
        recording any empty-text files — or ``failed`` with a user-facing
        message. A failed job leaves the (possibly empty) corpus in place so the
        user can see why it failed rather than having it silently vanish.
        """
        store, faiss_store, embedder_inst = _open_stores()
        audit_logger = AuditLogger(store)
        n_total = len(paths)
        try:
            audit_logger.update_run_status(run_id, "running")
            extractor = _make_extractor()

            def _on_progress(files_done: int, n_assertions: int) -> None:
                audit_logger.update_ingest_progress(
                    run_id, n_files_done=files_done, n_assertions=n_assertions
                )

            outcome = _ingest_uploaded_paths(
                paths,
                store=store,
                faiss_store=faiss_store,
                embedder=embedder_inst,
                extractor=extractor,
                config=config,
                corpus_id=corpus_id,
                progress_cb=_on_progress,
            )
            notes = (
                json.dumps({"empty_text_files": outcome.empty_text_files})
                if outcome.empty_text_files
                else None
            )
            audit_logger.end_ingest(
                run_id,
                n_files_total=n_total,
                n_files_done=n_total,
                n_assertions=outcome.n_assertions,
                run_status="done",
                notes=notes,
            )
            _log.info(
                "Ingest run %s done: %d files, %d assertions, %d empty-text files",
                run_id,
                n_total,
                outcome.n_assertions,
                len(outcome.empty_text_files),
            )
        except CrossCorpusDocumentError as err:
            names_by_id = {c.corpus_id: c.corpus_name for c in store.list_corpora()}
            existing_name = names_by_id.get(err.existing_corpus_id, err.existing_corpus_id)
            requested_name = names_by_id.get(err.requested_corpus_id, err.requested_corpus_id)
            audit_logger.update_run_status(
                run_id,
                "failed",
                error_message=(
                    f"A document already exists under corpus '{existing_name}' and "
                    f"cannot be re-uploaded into '{requested_name}'."
                ),
            )
        except Exception as exc:
            _log.exception("Ingest run %s failed: %s", run_id, exc)
            audit_logger.update_run_status(
                run_id,
                "failed",
                error_message="Ingest failed unexpectedly. See server logs for details.",
            )
        finally:
            store.close()
            # The saved uploads are temp copies; their text is now in the store
            # (or the run failed). Either way they're no longer referenced, so
            # don't leak the staging dir — the old synchronous path only cleaned
            # up on failure, leaking it on every success.
            shutil.rmtree(upload_dir, ignore_errors=True)

    def _run_check_in_background(
        run_id: str,
        deep: bool,
        corpus_id: str,
        *,
        pairwise_override: bool | None = None,
        no_definitions: bool = False,
        max_cost_override: float | None = None,
    ) -> None:
        # SQLite handles can't safely be shared across threads, so the
        # background task opens its own store. The embedder is not needed for
        # check (only for ingest), so open faiss directly to avoid the ~800 MB
        # model load that _open_stores() would trigger.
        #
        # ADR-0017 Phase 3 overrides: when the Run Check modal posts an explicit
        # pairwise / no_definitions / max_cost value, derive a per-run config so
        # the modal-driven flow respects those flags without mutating the
        # process-wide ``config``. None overrides leave the app-level value in
        # effect; the sole entry point is ``POST /corpora/{id}/run``.
        from consistency_checker.pipeline import CostCeilingExceeded
        from consistency_checker.pipeline import check as run_check

        store = AssertionStore(config.db_path)
        store.migrate()
        audit_logger = AuditLogger(store)
        try:
            # Belt-and-suspenders: the POST route rejects non-finite /
            # negative max_cost, but Pydantic's model_copy(update=...) skips
            # field validators on frozen models, so a stray legacy caller
            # could otherwise smuggle a bad value past Config.max_cost_usd's
            # ge=0 constraint. Re-run validators via model_validate on the
            # merged values and treat any failure as a clean "failed" run
            # (not a silent process-level crash).
            try:
                updates: dict[str, Any] = {"enable_multi_party": deep}
                if pairwise_override is not None:
                    updates["pairwise_enabled"] = pairwise_override
                if max_cost_override is not None:
                    if not math.isfinite(max_cost_override) or max_cost_override < 0:
                        raise ValueError(
                            f"max_cost_override {max_cost_override} is invalid "
                            "(must be a finite non-negative number)."
                        )
                    updates["max_cost_usd"] = max_cost_override
                effective_cfg = config.model_validate(
                    {**config.model_dump(), **updates},
                )
            except Exception as exc:
                _log.warning("Run %s aborted at config validation: %s", run_id, exc)
                audit_logger.update_run_status(
                    run_id,
                    "failed",
                    error_message="Invalid run configuration. See server logs for details.",
                )
                return

            faiss_store = FaissStore.open_or_create(
                index_path=effective_cfg.faiss_path,
                id_map_path=effective_cfg.faiss_path.with_suffix(".idmap.json"),
            )
            try:
                # ADR-0015: only construct the NLI checker when the pairwise
                # pass is enabled. Skipping it avoids the ~800 MB model
                # download / RSS hit for operators who only want the
                # definition pass.
                nli_inst: NliChecker | None = None
                if effective_cfg.pairwise_enabled:
                    if nli_checker is None:
                        from consistency_checker.check.nli_checker import (
                            TransformerNliChecker,
                        )

                        nli_inst = TransformerNliChecker(model_name=effective_cfg.nli_model)
                    else:
                        nli_inst = nli_checker
                if judge is None:
                    from consistency_checker.pipeline import make_judge

                    judge_inst: Judge = make_judge(effective_cfg)
                else:
                    judge_inst = judge
                mp_judge = multi_party_judge
                if mp_judge is None and deep:
                    from consistency_checker.pipeline import make_multi_party_judge

                    mp_judge = make_multi_party_judge(effective_cfg)

                from consistency_checker.check.definition_checker import (
                    DefinitionChecker,
                )

                def_checker: DefinitionChecker | None
                if no_definitions:
                    # Mirror CLI's `--no-definitions`: skip the definition pass
                    # entirely (the pipeline treats `definition_checker=None`
                    # as "definitions disabled").
                    def_checker = None
                elif definition_judge is not None:
                    def_checker = DefinitionChecker(
                        judge=definition_judge,
                        org_scope_enabled=effective_cfg.org_scope_enabled,
                    )
                else:
                    from consistency_checker.pipeline import make_definition_checker

                    def_checker = make_definition_checker(effective_cfg)

                run_check(
                    effective_cfg,
                    store=store,
                    faiss_store=faiss_store,
                    nli_checker=nli_inst,
                    judge=judge_inst,
                    audit_logger=audit_logger,
                    multi_party_judge=mp_judge if deep else None,
                    definition_checker=def_checker,
                    run_id=run_id,
                    corpus_id=corpus_id,
                )
            except CostCeilingExceeded as exc:
                # ADR-0016: surface the budget-guardrail outcome with a clean
                # diagnostic instead of dumping a generic traceback into the
                # UI's failure field.
                _log.info("Run %s aborted by max_cost_usd ceiling: %s", run_id, exc)
                audit_logger.update_run_status(
                    run_id,
                    "failed",
                    error_message=(
                        f"Estimated cost ${exc.estimated_high:.4f} exceeds "
                        f"max_cost_usd ${exc.ceiling:.4f}. Raise the ceiling, "
                        f"disable pairwise/definitions, or narrow the corpus."
                    ),
                )
            except Exception as exc:
                _log.exception("Run %s failed: %s", run_id, exc)
                audit_logger.update_run_status(
                    run_id, "failed", error_message=_GENERIC_FAILURE_MESSAGE
                )
        finally:
            store.close()

    @app.get("/runs/{run_id}/stats", response_class=HTMLResponse)
    def run_stats_fragment(
        request: Request,
        run_id: str,
        corpus: str | None = Query(default=None),
    ) -> HTMLResponse:
        # Returning the final fragment (no polling attrs) is how the
        # self-polling loop stops once the run terminates.
        store, audit = _open_audit()
        try:
            run = audit.get_run(run_id)
            if run is None:
                raise HTTPException(status_code=404, detail=f"run {run_id} not found")
            status = _infer_run_status(run)
            counters = _live_counters(run, audit)
            banner = _corpus_banner_context(store, config, run_id=run.run_id, corpus_id=corpus)
        finally:
            store.close()
        if status == "failed":
            template = "cc__stats_failed.html"
        elif status == "done":
            template = "cc__stats_final.html"
        else:
            template = "cc__stats_live.html"
        return templates.TemplateResponse(
            request,
            template,
            {"status": status, "counters": counters, **banner},
        )

    @app.get("/tabs/{tab}", response_class=PlainTextResponse)
    def legacy_tab_gone(tab: str) -> PlainTextResponse:
        """ADR-0017 Phase 6 tombstone for the deleted 7-tab UI.

        Every former tab (documents, assertions, definitions, stats, ingest,
        action_items, process) now lives in the single-page shell or its
        drawers. The live per-corpus routes are ``/corpora/{id}/drawer/*`` and
        ``/runs/{id}/stats`` — none of which match this ``/tabs/{tab}`` path.
        """
        return PlainTextResponse(_LEGACY_GONE_BODY, status_code=410)

    @app.post("/verdicts", response_class=HTMLResponse)
    def post_verdict(
        request: Request,
        pair_key: str = Form(...),
        detector_type: str = Form(...),
        verdict: str = Form(...),
        prior_verdict: str = Form(""),
    ) -> HTMLResponse:
        if detector_type not in {"contradiction", "definition_inconsistency", "multi_party"}:
            raise HTTPException(status_code=400, detail=f"unknown detector_type {detector_type!r}")
        if verdict not in {"confirmed", "false_positive", "dismissed"}:
            raise HTTPException(status_code=400, detail=f"unknown verdict {verdict!r}")
        if _PAIR_KEY_RE.fullmatch(pair_key) is None:
            raise HTTPException(status_code=400, detail="invalid pair_key format")

        store, audit = _open_audit()
        try:
            audit.set_reviewer_verdict(
                pair_key=pair_key,
                detector_type=detector_type,  # type: ignore[arg-type]
                verdict=verdict,  # type: ignore[arg-type]
            )
            counts = audit.count_reviewer_verdicts(detector_type=detector_type)  # type: ignore[arg-type]
            reviewed_count = sum(counts.values())
            total_count = _count_total_findings(store, detector_type)
        finally:
            store.close()

        actions = templates.get_template("cc__finding_actions.html").render(
            pair_key=pair_key,
            detector_type=detector_type,
            reviewer_verdict=verdict,
            reviewer_label=VERDICT_LABELS[verdict],
        )
        toast = templates.get_template("cc__verdict_toast.html").render(
            verdict_label=VERDICT_LABELS[verdict],
            pair_key=pair_key,
            detector_type=detector_type,
            prior_verdict=prior_verdict,
        )
        progress = templates.get_template("cc__progress_count.html").render(
            detector_type=detector_type,
            reviewed_count=reviewed_count,
            total_count=total_count,
        )
        # `actions` swaps the originating card's verdict region in place (the
        # button's hx-target is its own #cc-actions-… span); toast + progress
        # ride along OOB; HX-Trigger fires the filter chips' self-refresh.
        response = HTMLResponse(content=actions + toast + progress)
        response.headers["HX-Trigger"] = "verdict-changed"
        return response

    @app.post("/verdicts/undo", response_class=HTMLResponse)
    def post_verdict_undo(
        request: Request,
        pair_key: str = Form(...),
        detector_type: str = Form(...),
        prior_verdict: str = Form(""),
    ) -> HTMLResponse:
        if detector_type not in {"contradiction", "definition_inconsistency", "multi_party"}:
            raise HTTPException(status_code=400, detail=f"unknown detector_type {detector_type!r}")
        if _PAIR_KEY_RE.fullmatch(pair_key) is None:
            raise HTTPException(status_code=400, detail="invalid pair_key format")
        if prior_verdict not in {"", "confirmed", "false_positive", "dismissed"}:
            raise HTTPException(
                status_code=400,
                detail=f"unknown prior_verdict {prior_verdict!r}",
            )
        store, audit = _open_audit()
        try:
            if prior_verdict == "":
                audit.delete_reviewer_verdict(
                    pair_key=pair_key,
                    detector_type=detector_type,  # type: ignore[arg-type]
                )
            else:
                audit.set_reviewer_verdict(
                    pair_key=pair_key,
                    detector_type=detector_type,  # type: ignore[arg-type]
                    verdict=prior_verdict,  # type: ignore[arg-type]
                )
        finally:
            store.close()
        # Both callers (the marked card's undo and the toast's undo) target the
        # finding's #cc-actions-… span by id, so we re-render that span in its
        # post-undo state (open when cleared) and let HX-Trigger refresh the
        # filter-chip counts. Replaces the old full-page HX-Redirect.
        reviewer_verdict = prior_verdict or None
        actions = templates.get_template("cc__finding_actions.html").render(
            pair_key=pair_key,
            detector_type=detector_type,
            reviewer_verdict=reviewer_verdict,
            reviewer_label=VERDICT_LABELS[prior_verdict] if prior_verdict else None,
        )
        response = HTMLResponse(content=actions)
        response.headers["HX-Trigger"] = "verdict-changed"
        return response

    return app


@dataclass(frozen=True, slots=True)
class IngestOutcome:
    """Result of ingesting a batch of uploaded files.

    ``empty_text_files`` lists the names of files that loaded but yielded no
    extractable text (scanned images when OCR is unavailable). They contribute
    zero assertions and are surfaced to the user rather than silently dropped.
    """

    n_assertions: int
    empty_text_files: list[str]


def _ingest_uploaded_paths(
    paths: list[Path],
    *,
    store: AssertionStore,
    faiss_store: FaissStore,
    embedder: Embedder,
    extractor: Extractor,
    config: Config,
    corpus_id: str,
    progress_cb: Callable[[int, int], None] | None = None,
) -> IngestOutcome:
    """Run loader → chunker → extractor → embedder on a list of file paths.

    Mirrors :func:`pipeline.ingest` but takes explicit paths instead of walking
    a directory — the web upload doesn't have a single corpus_dir, just a
    handful of just-saved files. ``progress_cb(files_done, n_assertions)`` is
    invoked after each file so a background caller can stream live progress.
    """
    junk_audit = (
        JunkAudit(config.data_dir / "junk_drops.jsonl") if config.junk_filter_enabled else None
    )
    ocr_audit = OcrAudit(config.data_dir / "ocr_events.jsonl") if config.ocr_enabled else None
    n_assertions = 0
    empty_text_files: list[str] = []
    for files_done, path in enumerate(paths, start=1):
        loaded = load_path(
            path,
            junk_filter_enabled=config.junk_filter_enabled,
            junk_audit=junk_audit,
            ocr_enabled=config.ocr_enabled,
            ocr_audit=ocr_audit,
        )
        if not loaded.text.strip():
            empty_text_files.append(path.name)
        doc = loaded.document
        if config.org_grouping_enabled:
            res = extractor.identify_org(title=doc.title, text=loaded.text)
            doc = replace(doc, org_label=res.label, org_reason=res.reason)
        store.add_document(doc, corpus_id=corpus_id)
        for chunk in chunk_document(
            loaded,
            max_chars=config.chunk_max_chars,
            overlap_chars=config.chunk_overlap_chars,
        ):
            assertions = extractor.extract(chunk)
            if assertions:
                store.add_assertions(assertions)
                n_assertions += len(assertions)
        if progress_cb is not None:
            progress_cb(files_done, n_assertions)
    embed_pending(store, faiss_store, embedder)
    if junk_audit is not None and junk_audit.counts:
        _log.info("Junk filter dropped (text stage): %s", junk_audit.counts)
    if ocr_audit is not None and ocr_audit.counts:
        _log.info("OCR fallback: %s", ocr_audit.counts)
    return IngestOutcome(n_assertions=n_assertions, empty_text_files=empty_text_files)
