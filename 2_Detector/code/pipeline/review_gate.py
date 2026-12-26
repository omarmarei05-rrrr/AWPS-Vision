"""Review gate: no pseudo-labelling and no training before Omar approves the human review.

Omar (2026-10-01): "Do NOT run section B or any training until I send the aggregated review
results back and approve." The approval is a committed file, reports/review/REVIEW_APPROVAL.md,
written only after Omar's explicit approval in chat; it must contain the lines

    status: approved
    approved_by: Omar
    review_summary: <path of the aggregated summary that was approved>

Laptop smoke tests on the tiny sample dataset set AWPS_SAMPLE_RUN=1 (they never touch the real
dataset or Drive); Colab never sets it.
"""

from __future__ import annotations

import os
import re

from awps_od.utils.config import PROJECT_ROOT

APPROVAL = PROJECT_ROOT / "reports" / "review" / "REVIEW_APPROVAL.md"


class ReviewNotApproved(RuntimeError):
    pass


def review_approved() -> bool:
    if not APPROVAL.exists():
        return False
    t = APPROVAL.read_text(encoding="utf-8")
    return bool(re.search(r"^status:\s*approved\s*$", t, re.M)
                and re.search(r"^approved_by:\s*Omar\s*$", t, re.M))


def require_review_approval(what: str) -> None:
    if os.environ.get("AWPS_SAMPLE_RUN") == "1":
        return
    if not review_approved():
        raise ReviewNotApproved(
            f"{what} is blocked: the human dataset review has not been approved yet "
            "(reports/review/REVIEW_APPROVAL.md missing or not 'status: approved'). "
            "Run section R, send the aggregated review results to Omar, wait for his approval.")


def _require_line(key: str, msg: str) -> None:
    if os.environ.get("AWPS_SAMPLE_RUN") == "1":
        return
    t = APPROVAL.read_text(encoding="utf-8") if APPROVAL.exists() else ""
    if not re.search(rf"^{key}:\s*approved\s*$", t, re.M):
        raise ReviewNotApproved(msg)


def require_full_b_approval() -> None:
    """D45: Omar approved the Section B PILOT only. A full pseudo-label run additionally needs
    the line `full_b: approved` in REVIEW_APPROVAL.md (added only after he has seen the pilot
    tables and examples and writes "approve B full")."""
    _require_line("full_b", "Full Section B run is blocked: only the pilot is approved (D45). "
                  "Run with --pilot, show Omar the pilot report + examples, wait for 'approve B full'.")


def require_training_approval(run_id: str | None = None) -> None:
    """The review approval alone does not unlock training: it also needs `training: approved`
    (added only after Omar writes "approve training"). Approval is per run (D39/D41): the line
    `training_runs: <id>, <id>` lists the run ids Omar approved; other runs are refused."""
    _require_line("training", "Training is blocked: needs 'approve training' from Omar "
                  "(line `training: approved` in reports/review/REVIEW_APPROVAL.md).")
    if run_id is None or os.environ.get("AWPS_SAMPLE_RUN") == "1":
        return
    m = re.search(r"^training_runs:\s*(.*)$", APPROVAL.read_text(encoding="utf-8"), re.M)
    runs = {r.strip() for r in m.group(1).split(",")} if m else set()
    if run_id not in runs:
        raise ReviewNotApproved(f"Training run {run_id} is not approved (training_runs: "
                                f"{sorted(runs)}). Ask Omar to approve this run.")
