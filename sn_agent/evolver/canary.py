"""A single, explicitly selected canary with bounded admissions and outcome checks."""
from __future__ import annotations

import time

from sn_agent.eval.outcomes import completion_verdict
from sn_agent.evolver.control_store import read_document, transaction, write_document


def start_trial(data_dir, version, baseline, *, max_runs=20, max_seconds=3600):
    if max_runs < 1 or max_seconds <= 0:
        raise ValueError("Canary budgets must be positive")
    with transaction(data_dir):
        current = read_document(data_dir, "canary_trial")
        if current and current["state"] == "canary" and current["version"] != version:
            raise ValueError("An active canary already exists")
        if current and current["version"] == version:
            return current
        trial = {"state": "canary", "version": version, "baseline": baseline,
                 "max_runs": max_runs, "deadline": time.time() + max_seconds,
                 "admitted": [], "reason_code": "awaiting_outcomes"}
        write_document(data_dir, "canary_trial", trial)
        return trial


def admit(data_dir, run_id):
    from sn_agent.evolver.deployer import channel_version

    with transaction(data_dir):
        trial = read_document(data_dir, "canary_trial")
        if not trial or trial["state"] != "canary" or time.time() >= trial["deadline"]:
            raise ValueError("Canary is inactive or expired; use stable")
        if channel_version(data_dir, "canary") != trial["version"]:
            raise ValueError("Canary channel changed; await assessment")
        if run_id not in trial["admitted"]:
            if len(trial["admitted"]) >= trial["max_runs"]:
                raise ValueError("Canary admission budget exhausted; await assessment")
            trial["admitted"].append(run_id)
            write_document(data_dir, "canary_trial", trial)
        return trial["version"]


def assess(data_dir, *, min_runs=2, tolerance=.25):
    from sn_agent.evolver.deployer import channel_version, rollback_channel
    from sn_agent.evolver.sentinel import _read_ledger

    with transaction(data_dir):
        trial = read_document(data_dir, "canary_trial")
        if not trial or trial["state"] != "canary":
            return None
        if channel_version(data_dir, "canary") != trial["version"]:
            trial.update(state="hold", reason_code="channel_changed")
        else:
            # A resumed run contributes one final observation, not independent turns.
            runs = {row["run_id"]: row for row in _read_ledger(data_dir)
                    if row.get("stable_version") == trial["version"] and row["run_id"] in trial["admitted"]}
            known = [row for row in runs.values() if completion_verdict(row) != "unknown"]
            failed = sum(completion_verdict(row) == "fail" for row in known)
            trial.update(observed_runs=len(runs), known_outcomes=len(known), failed=failed)
            if len(known) >= min_runs and failed / len(known) > tolerance:
                rollback_channel(data_dir, "canary", expected_version=trial["version"])
                trial.update(state="rollback", reason_code="canary_failure_rate")
            elif len(runs) >= trial["max_runs"] or time.time() >= trial["deadline"]:
                # Passing canary is additional evidence, never an automatic stable promotion.
                ready = len(known) >= min_runs and len(known) == len(runs)
                trial.update(state="hold", reason_code="ready_for_frozen_gate" if ready else "insufficient_outcomes")
        write_document(data_dir, "canary_trial", trial)
        return trial
