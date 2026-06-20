"""SQLite-backed audit logger.

Persists every judge verdict (contradiction / not_contradiction / uncertain) so
a run is fully reproducible from logged inputs alone. Findings are organised
under a ``pipeline_runs`` row that records the run's config and totals.

The schema lives in ``consistency_checker/index/migrations/0002_audit.sql`` and
is applied via the same :meth:`AssertionStore.migrate` pump as the canonical
tables — there is one database, one migration journal.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

from consistency_checker.audit.reviewer import DetectorType, ReviewerVerdict, ReviewerVerdictLabel
from consistency_checker.check.gate import CandidatePair
from consistency_checker.check.llm_judge import JudgeVerdict
from consistency_checker.check.nli_checker import NliResult
from consistency_checker.check.providers.base import CONTRADICTION_VERDICTS
from consistency_checker.extract.schema import hash_id
from consistency_checker.index.assertion_store import AssertionStore
from consistency_checker.logging_setup import get_logger

if TYPE_CHECKING:
    from consistency_checker.check.definition_checker import DefinitionFinding

_log = get_logger(__name__)

RunStatus = Literal["pending", "running", "done", "failed"]
RunKind = Literal["check", "ingest"]


@dataclass(frozen=True, slots=True)
class PipelineRun:
    """One scan from ingest through report."""

    run_id: str
    started_at: datetime | None
    finished_at: datetime | None
    config_json: str | None
    n_assertions: int
    n_pairs_gated: int
    n_pairs_judged: int
    n_findings: int
    notes: str | None
    run_status: RunStatus = "pending"
    error_message: str | None = None
    corpus_id: str | None = None
    run_kind: RunKind = "check"
    n_files_total: int = 0
    n_files_done: int = 0


@dataclass(frozen=True, slots=True)
class Finding:
    """One judge verdict in a run."""

    finding_id: str
    run_id: str
    assertion_a_id: str
    assertion_b_id: str
    gate_score: float | None
    nli_label: str | None
    nli_p_contradiction: float | None
    nli_p_entailment: float | None
    nli_p_neutral: float | None
    judge_verdict: str | None
    judge_rationale: str | None
    evidence_spans: list[str] = field(default_factory=list)
    created_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class MultiPartyFinding:
    """One multi-document conditional contradiction (ADR-0006, F1).

    ``assertion_ids`` has at least three entries; ``doc_ids`` has at least two
    distinct entries. ``triangle_edge_scores`` is the list of FAISS-similarity
    edges that survived Stage A for the three assertion ids, stored verbatim
    so a replay can re-rank triangles without re-running the gate.
    """

    finding_id: str
    run_id: str
    assertion_ids: list[str]
    doc_ids: list[str]
    triangle_edge_scores: list[tuple[str, str, float]]
    judge_verdict: str | None
    judge_rationale: str | None
    evidence_spans: list[str] = field(default_factory=list)
    created_at: datetime | None = None


def _parse_ts(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value))


def _row_to_run(row: sqlite3.Row) -> PipelineRun:
    keys = row.keys()
    return PipelineRun(
        run_id=row["run_id"],
        started_at=_parse_ts(row["started_at"]),
        finished_at=_parse_ts(row["finished_at"]),
        config_json=row["config_json"],
        n_assertions=int(row["n_assertions"]),
        n_pairs_gated=int(row["n_pairs_gated"]),
        n_pairs_judged=int(row["n_pairs_judged"]),
        n_findings=int(row["n_findings"]),
        notes=row["notes"],
        run_status=row["run_status"],
        error_message=row["error_message"],
        corpus_id=row["corpus_id"] if "corpus_id" in keys else None,
        run_kind=row["run_kind"] if "run_kind" in keys else "check",
        n_files_total=int(row["n_files_total"]) if "n_files_total" in keys else 0,
        n_files_done=int(row["n_files_done"]) if "n_files_done" in keys else 0,
    )


def _row_to_finding(row: sqlite3.Row) -> Finding:
    spans_json = row["evidence_spans_json"]
    spans = json.loads(spans_json) if spans_json else []
    return Finding(
        finding_id=row["finding_id"],
        run_id=row["run_id"],
        assertion_a_id=row["assertion_a_id"],
        assertion_b_id=row["assertion_b_id"],
        gate_score=row["gate_score"],
        nli_label=row["nli_label"],
        nli_p_contradiction=row["nli_p_contradiction"],
        nli_p_entailment=row["nli_p_entailment"],
        nli_p_neutral=row["nli_p_neutral"],
        judge_verdict=row["judge_verdict"],
        judge_rationale=row["judge_rationale"],
        evidence_spans=spans,
        created_at=_parse_ts(row["created_at"]),
    )


def _row_to_multi_party_finding(row: sqlite3.Row) -> MultiPartyFinding:
    spans_json = row["evidence_spans_json"]
    spans = json.loads(spans_json) if spans_json else []
    edges_json = row["triangle_edge_scores_json"]
    raw_edges = json.loads(edges_json) if edges_json else []
    edges: list[tuple[str, str, float]] = [(str(a), str(b), float(s)) for a, b, s in raw_edges]
    return MultiPartyFinding(
        finding_id=row["finding_id"],
        run_id=row["run_id"],
        assertion_ids=list(json.loads(row["assertion_ids_json"])),
        doc_ids=list(json.loads(row["doc_ids_json"])),
        triangle_edge_scores=edges,
        judge_verdict=row["judge_verdict"],
        judge_rationale=row["judge_rationale"],
        evidence_spans=spans,
        created_at=_parse_ts(row["created_at"]),
    )


def _row_to_reviewer_verdict(row: sqlite3.Row) -> ReviewerVerdict:
    return ReviewerVerdict(
        pair_key=row["pair_key"],
        detector_type=row["detector_type"],
        verdict=row["verdict"],
        set_at=_parse_ts(row["set_at"]),
        note=row["note"],
    )


class AuditLogger:
    """Records pipeline runs and per-pair judge verdicts in the assertion store."""

    def __init__(self, store: AssertionStore) -> None:
        self._store = store
        # Reach into the underlying connection — the audit logger lives in the
        # same SQLite database as the canonical tables on purpose.
        self._conn: sqlite3.Connection = store._conn

    # --- run lifecycle ------------------------------------------------------

    def begin_run(
        self,
        *,
        run_id: str | None = None,
        config: dict[str, Any] | None = None,
        notes: str | None = None,
        run_status: RunStatus = "running",
        corpus_id: str | None = None,
        run_kind: RunKind = "check",
        n_files_total: int = 0,
    ) -> str:
        rid = run_id or uuid.uuid4().hex
        config_json = json.dumps(config, default=str) if config is not None else None
        with self._conn:
            self._conn.execute(
                "INSERT INTO pipeline_runs "
                "(run_id, config_json, notes, run_status, corpus_id, run_kind, n_files_total) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (rid, config_json, notes, run_status, corpus_id, run_kind, n_files_total),
            )
        return rid

    def update_ingest_progress(self, run_id: str, *, n_files_done: int, n_assertions: int) -> None:
        """Bump an ingest job's live counters so the SSE poller advances the bar."""
        with self._conn:
            self._conn.execute(
                "UPDATE pipeline_runs SET n_files_done = ?, n_assertions = ? WHERE run_id = ?",
                (n_files_done, n_assertions, run_id),
            )

    def end_ingest(
        self,
        run_id: str,
        *,
        n_files_total: int,
        n_files_done: int,
        n_assertions: int,
        run_status: RunStatus = "done",
        notes: str | None = None,
        error_message: str | None = None,
    ) -> None:
        """Finalise an ingest job. ``notes`` carries the empty-text-file JSON (C).

        Write-once on the terminal state (``... NOT IN ('done', 'failed')``): if
        a user force-cleared this run while its worker was still alive, the clear
        already wrote ``failed`` and this finalisation must not flip it back.
        """
        finished = datetime.now(UTC).replace(tzinfo=None).isoformat(timespec="seconds")
        with self._conn:
            self._conn.execute(
                "UPDATE pipeline_runs SET finished_at = ?, n_files_total = ?, "
                "n_files_done = ?, n_assertions = ?, run_status = ?, notes = ?, "
                "error_message = ? WHERE run_id = ? AND run_status NOT IN ('done', 'failed')",
                (
                    finished,
                    n_files_total,
                    n_files_done,
                    n_assertions,
                    run_status,
                    notes,
                    error_message,
                    run_id,
                ),
            )

    def end_run(
        self,
        run_id: str,
        *,
        n_assertions: int = 0,
        n_pairs_gated: int = 0,
        n_pairs_judged: int = 0,
        n_findings: int | None = None,
        run_status: RunStatus = "done",
    ) -> None:
        if n_findings is None:
            verdicts = sorted(CONTRADICTION_VERDICTS)
            placeholders = ", ".join("?" * len(verdicts))
            pair_count = self._conn.execute(
                f"SELECT COUNT(*) FROM findings WHERE run_id = ? "
                f"AND judge_verdict IN ({placeholders})",
                (run_id, *verdicts),
            ).fetchone()[0]
            mp_count = self._conn.execute(
                "SELECT COUNT(*) FROM multi_party_findings WHERE run_id = ? "
                "AND judge_verdict = 'multi_party_contradiction'",
                (run_id,),
            ).fetchone()[0]
            n_findings = int(pair_count) + int(mp_count)
        finished = datetime.now(UTC).replace(tzinfo=None).isoformat(timespec="seconds")
        with self._conn:
            # Write-once terminal state: a run already force-cleared to 'failed'
            # (or otherwise terminal) must not be flipped by a late finalisation.
            self._conn.execute(
                "UPDATE pipeline_runs SET finished_at = ?, n_assertions = ?, "
                "n_pairs_gated = ?, n_pairs_judged = ?, n_findings = ?, "
                "run_status = ? WHERE run_id = ? AND run_status NOT IN ('done', 'failed')",
                (
                    finished,
                    n_assertions,
                    n_pairs_gated,
                    n_pairs_judged,
                    n_findings,
                    run_status,
                    run_id,
                ),
            )

    def update_run_status(
        self, run_id: str, status: RunStatus, *, error_message: str | None = None
    ) -> None:
        # Stamp finished_at when transitioning to a terminal state so a run that
        # fails via this path (ingest and check both do) doesn't keep a NULL
        # finished_at. Non-terminal transitions ('running') leave it NULL.
        #
        # Terminal transitions are write-once (``... NOT IN ('done', 'failed')``)
        # so a force-clear and a racing worker finalisation can't ping-pong the
        # status; whichever reaches a terminal state first wins. A non-terminal
        # transition ('pending'->'running') stays unconditional.
        finished_at = (
            datetime.now(UTC).replace(tzinfo=None).isoformat(timespec="seconds")
            if status in ("done", "failed")
            else None
        )
        with self._conn:
            if finished_at is not None:
                self._conn.execute(
                    "UPDATE pipeline_runs SET run_status = ?, error_message = ?, "
                    "finished_at = ? WHERE run_id = ? AND run_status NOT IN ('done', 'failed')",
                    (status, error_message, finished_at, run_id),
                )
            else:
                self._conn.execute(
                    "UPDATE pipeline_runs SET run_status = ?, error_message = ? WHERE run_id = ?",
                    (status, error_message, run_id),
                )

    # --- writes -------------------------------------------------------------

    def record_finding(
        self,
        run_id: str,
        *,
        candidate: CandidatePair,
        nli: NliResult | None,
        verdict: JudgeVerdict,
    ) -> str:
        a_id = candidate.a.assertion_id
        b_id = candidate.b.assertion_id
        finding_id = hash_id(run_id, a_id, b_id)
        spans_json = json.dumps(verdict.evidence_spans)
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO findings ("
                "finding_id, run_id, assertion_a_id, assertion_b_id, "
                "gate_score, nli_label, nli_p_contradiction, nli_p_entailment, nli_p_neutral, "
                "judge_verdict, judge_rationale, evidence_spans_json"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    finding_id,
                    run_id,
                    a_id,
                    b_id,
                    candidate.score,
                    nli.label if nli else None,
                    nli.p_contradiction if nli else None,
                    nli.p_entailment if nli else None,
                    nli.p_neutral if nli else None,
                    verdict.verdict,
                    verdict.rationale,
                    spans_json,
                ),
            )
        return finding_id

    def record_definition_finding(
        self,
        run_id: str,
        *,
        finding: DefinitionFinding,
    ) -> str:
        """Persist a definition-inconsistency finding into the shared findings table.

        Uses ``detector_type='definition_inconsistency'``. The NLI and gate-score
        columns are intentionally left null — the definition detector bypasses
        the NLI gate (term-grouping replaces it).
        """
        a_id = finding.pair.a.assertion_id
        b_id = finding.pair.b.assertion_id
        finding_id = hash_id(run_id, "definition", a_id, b_id)
        spans_json = json.dumps(finding.verdict.evidence_spans)
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO findings ("
                "finding_id, run_id, assertion_a_id, assertion_b_id, "
                "gate_score, nli_label, nli_p_contradiction, nli_p_entailment, nli_p_neutral, "
                "judge_verdict, judge_rationale, evidence_spans_json, "
                "detector_type"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    finding_id,
                    run_id,
                    a_id,
                    b_id,
                    None,
                    None,
                    None,
                    None,
                    None,
                    finding.verdict.verdict,
                    finding.verdict.rationale,
                    spans_json,
                    "definition_inconsistency",
                ),
            )
        return finding_id

    def record_multi_party_finding(
        self,
        run_id: str,
        *,
        assertion_ids: list[str],
        doc_ids: list[str],
        triangle_edge_scores: list[tuple[str, str, float]] | None = None,
        judge_verdict: str,
        judge_rationale: str | None = None,
        evidence_spans: list[str] | None = None,
    ) -> str:
        """Insert a row into ``multi_party_findings``.

        ``finding_id`` is a content hash over the run and the sorted assertion
        ids, so re-recording the same triangle within a run replaces the
        existing row (idempotent).
        """
        if len(assertion_ids) < 3:
            raise ValueError("multi-party finding needs at least 3 assertion ids")
        sorted_ids = sorted(assertion_ids)
        if len({d for d in doc_ids}) < 2:
            raise ValueError("multi-party finding spans must include >= 2 distinct doc ids")
        finding_id = hash_id(run_id, *sorted_ids)
        edges_payload = (
            json.dumps([[a, b, s] for a, b, s in triangle_edge_scores])
            if triangle_edge_scores is not None
            else None
        )
        spans_payload = json.dumps(evidence_spans if evidence_spans is not None else [])
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO multi_party_findings ("
                "finding_id, run_id, assertion_ids_json, doc_ids_json, "
                "triangle_edge_scores_json, judge_verdict, "
                "judge_rationale, evidence_spans_json"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    finding_id,
                    run_id,
                    json.dumps(sorted_ids),
                    json.dumps(list(doc_ids)),
                    edges_payload,
                    judge_verdict,
                    judge_rationale,
                    spans_payload,
                ),
            )
            # FK side table (migration 0005) — referential integrity into
            # assertions. The INSERT OR REPLACE above cascade-deletes any prior
            # join rows for this finding_id, so this only ever inserts fresh.
            self._conn.executemany(
                "INSERT INTO multi_party_finding_assertions "
                "(finding_id, assertion_id, position) VALUES (?, ?, ?)",
                [(finding_id, aid, idx) for idx, aid in enumerate(sorted_ids)],
            )
        return finding_id

    def set_reviewer_verdict(
        self,
        *,
        pair_key: str,
        detector_type: DetectorType,
        verdict: ReviewerVerdictLabel,
        note: str | None = None,
    ) -> None:
        """UPSERT a reviewer verdict. Refreshes set_at on every call."""
        with self._conn:
            self._conn.execute(
                "INSERT INTO reviewer_verdicts (pair_key, detector_type, verdict, note) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT (pair_key, detector_type) "
                "DO UPDATE SET verdict = excluded.verdict, "
                "              note = excluded.note, "
                "              set_at = CURRENT_TIMESTAMP",
                (pair_key, detector_type, verdict, note),
            )

    def delete_reviewer_verdict(self, *, pair_key: str, detector_type: DetectorType) -> None:
        """Remove a verdict (backs the undo toast for first-click cases)."""
        with self._conn:
            self._conn.execute(
                "DELETE FROM reviewer_verdicts WHERE pair_key = ? AND detector_type = ?",
                (pair_key, detector_type),
            )

    def get_reviewer_verdicts_bulk(
        self,
        keys: Sequence[tuple[str, DetectorType]],
    ) -> dict[tuple[str, str], ReviewerVerdict]:
        """Fetch verdicts for the given (pair_key, detector_type) tuples.

        Uses SQLite IN (VALUES (?, ?), ...) for batch lookup in one query.
        Missing keys are absent from the returned dict.
        """
        if not keys:
            return {}
        values_placeholders = ", ".join("(?, ?)" for _ in keys)
        flat: list[str] = []
        for pk, dt in keys:
            flat.extend([pk, dt])
        rows = self._conn.execute(
            f"SELECT pair_key, detector_type, verdict, set_at, note "
            f"FROM reviewer_verdicts "
            f"WHERE (pair_key, detector_type) IN (VALUES {values_placeholders})",
            flat,
        ).fetchall()
        return {(r["pair_key"], r["detector_type"]): _row_to_reviewer_verdict(r) for r in rows}

    def count_reviewer_verdicts(
        self, *, detector_type: DetectorType | None = None
    ) -> dict[str, int]:
        """Counts per verdict label. Used for 'X of N reviewed' progress."""
        if detector_type is None:
            sql = "SELECT verdict, COUNT(*) AS c FROM reviewer_verdicts GROUP BY verdict"
            params: tuple[str, ...] = ()
        else:
            sql = (
                "SELECT verdict, COUNT(*) AS c FROM reviewer_verdicts "
                "WHERE detector_type = ? GROUP BY verdict"
            )
            params = (detector_type,)
        return {r["verdict"]: int(r["c"]) for r in self._conn.execute(sql, params).fetchall()}

    # --- reads --------------------------------------------------------------

    def get_run(self, run_id: str) -> PipelineRun | None:
        row = self._conn.execute(
            "SELECT * FROM pipeline_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        return _row_to_run(row) if row else None

    def most_recent_run(self) -> PipelineRun | None:
        """Return the most recently started run, or ``None`` if no runs exist."""
        row = self._conn.execute(
            "SELECT * FROM pipeline_runs ORDER BY started_at DESC, run_id DESC LIMIT 1"
        ).fetchone()
        return _row_to_run(row) if row else None

    def iter_findings(
        self,
        *,
        run_id: str | None = None,
        verdict: str | None = None,
        detector_type: str | None = None,
    ) -> Iterator[Finding]:
        clauses: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if verdict is not None:
            clauses.append("judge_verdict = ?")
            params.append(verdict)
        if detector_type is not None:
            clauses.append("detector_type = ?")
            params.append(detector_type)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        cursor = self._conn.execute(
            f"SELECT * FROM findings {where} ORDER BY created_at, finding_id",
            params,
        )
        for row in cursor:
            yield _row_to_finding(row)

    def get_finding(self, finding_id: str) -> Finding | None:
        row = self._conn.execute(
            "SELECT * FROM findings WHERE finding_id = ?", (finding_id,)
        ).fetchone()
        return _row_to_finding(row) if row else None

    def iter_multi_party_findings(
        self,
        *,
        run_id: str | None = None,
        verdict: str | None = None,
    ) -> Iterator[MultiPartyFinding]:
        """Iterate multi-party (triangle) findings, optionally filtered by run / verdict."""
        clauses: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if verdict is not None:
            clauses.append("judge_verdict = ?")
            params.append(verdict)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        cursor = self._conn.execute(
            f"SELECT * FROM multi_party_findings {where} ORDER BY created_at, finding_id",
            params,
        )
        for row in cursor:
            yield _row_to_multi_party_finding(row)

    def get_multi_party_finding(self, finding_id: str) -> MultiPartyFinding | None:
        row = self._conn.execute(
            "SELECT * FROM multi_party_findings WHERE finding_id = ?", (finding_id,)
        ).fetchone()
        return _row_to_multi_party_finding(row) if row else None
