#!/usr/bin/env python3
"""Resume the original B3 five-run GPT-OSS-20B evaluation with atomic call checkpoints.

Usage from the repository root:
  python scripts/B3_run_checkpoint5_20b.py --run-dir ... --output-dir ... run --start 3 --end 3

This launcher does not modify pipeline.py, prompts, clustering, or the original evaluation
script. It wraps actual IncidentAnalysis and batch-triage calls and replays only results
persisted for the SAME run, model, data, configuration, and ordered request.
"""
from __future__ import annotations

import argparse
import dataclasses
import fcntl
import hashlib
import json
import os
import runpy
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


MODEL = "openai/gpt-oss-20b"
PROVIDER = "groq"
RUNS = 5
USAGE_FIELDS = (
    "total_calls", "total_prompt_tokens", "total_completion_tokens",
    "total_tokens", "total_estimated_cost_usd",
)


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def canonical(obj: Any):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def digest(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def obj_digest(obj: Any):
    return hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


def atomic_json(path: Path, obj: Any):
    """Atomic same-directory replacement. Flush data before and directory after rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        fd = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if tmp.exists():
            tmp.unlink()


def immutable_json(path: Path, expected: Any):
    if path.exists():
        if canonical(read_json(path)) != canonical(expected):
            raise RuntimeError(f"Checkpoint identity/configuration mismatch: {path}. Refusing to replay.")
    else:
        atomic_json(path, expected)


def usage_snapshot(client):
    u = client.get_usage_report()
    return {key: u[key] for key in USAGE_FIELDS}


def usage_delta(before, after):
    result = {key: after[key] - before[key] for key in USAGE_FIELDS}
    if any(v < -1e-9 for v in result.values()):
        raise RuntimeError("Invalid negative usage delta.")
    return result


class Checkpoint:
    """Stores one record per completed analysis call, including any actual fallback.

    Replay the original pipeline control flow (including its existing bounded retries).
    A completed fallback is not selectively replaced in a resumed run.
    """
    def __init__(self, directory: Path, manifest: dict, incident_cls, triage_cls, usage_cls):
        self.directory = directory
        self.calls = directory / "calls"
        self.calls.mkdir(parents=True, exist_ok=True)
        if not (directory / "manifest.json").exists() and any(self.calls.glob("*.json")):
            raise RuntimeError("Existing checkpoints lack manifest. Refusing to mix results.")
        immutable_json(directory / "manifest.json", manifest)
        self.incident_cls = incident_cls
        self.triage_cls = triage_cls
        self.usage_cls = usage_cls
        self.sequence = 0
        self.restored = 0
        self.saved = 0
        self.bound = False

    def bind_client(self, client):
        if self.bound:
            return
        if client.provider != PROVIDER or client.model != MODEL:
            raise RuntimeError(f"Expected {PROVIDER}/{MODEL}, got {client.provider}/{client.model}.")
        # Exclude secrets and request pacing; keep inference and retry parameters identical.
        identity = {
            "provider": client.provider,
            "model": client.model,
            "base_url_sha256": obj_digest(client._base_url.rstrip("/")),
            "temperature": client._temperature,
            "max_tokens": client._max_tokens,
            "max_retries": client._max_retries,
            "timeout": client._timeout,
        }
        immutable_json(self.directory / "client.json", identity)
        self.bound = True

    def restore_usage(self, client, delta):
        if set(delta) != set(USAGE_FIELDS) or any(v < -1e-9 for v in delta.values()):
            raise RuntimeError("Malformed checkpoint usage record.")
        usage = self.usage_cls(
            prompt_tokens=int(delta["total_prompt_tokens"]),
            completion_tokens=int(delta["total_completion_tokens"]),
            total_tokens=int(delta["total_tokens"]),
            estimated_cost_usd=float(delta["total_estimated_cost_usd"]),
        )
        # Restore actual API calls/tokens captured in the previous process, not fake new calls.
        with client._usage_lock:
            client._total_usage = client._total_usage + usage
            client._call_count += int(delta["total_calls"])

    def restore_result(self, cls, data):
        result = dict(data)
        token = result.get("token_usage")
        if token is not None:
            result["token_usage"] = self.usage_cls(**token)
        return cls(**result)

    def call(self, client, kind, label, signature, cls, original):
        self.bind_client(client)
        self.sequence += 1
        path = self.calls / f"{self.sequence:04d}.json"
        identity = {"sequence": self.sequence, "kind": kind, "label": label,
                    "request_sha256": obj_digest(signature)}
        if path.exists():
            record = read_json(path)
            if record["identity"] != identity:
                raise RuntimeError(f"Checkpoint request mismatch at {path.name}. Refusing to reuse.")
            result = self.restore_result(cls, record["result"])
            self.restore_usage(client, record["usage_delta"])
            self.restored += 1
            print(f"[CHECKPOINT] RESTORED {label} ({path.name}) — no API call", flush=True)
            return result
        if any(p.name > path.name for p in self.calls.glob("*.json")):
            raise RuntimeError("Checkpoint call sequence contains a gap.")
        start = time.monotonic()
        before = usage_snapshot(client)
        result = original()
        after = usage_snapshot(client)
        if not isinstance(result, cls):
            raise RuntimeError(f"Unexpected response type for {label}: {type(result).__name__}")
        record = {"identity": identity, "created_utc": now(),
                  "result": dataclasses.asdict(result),
                  "usage_delta": usage_delta(before, after),
                  "call_seconds": round(time.monotonic() - start, 3)}
        atomic_json(path, record)
        self.saved += 1
        print(f"[CHECKPOINT] SAVED {label} ({path.name}) — tokens={record['usage_delta']['total_tokens']}",
              flush=True)
        return result

    def summary(self):
        records = [read_json(p) for p in sorted(self.calls.glob("*.json"))]
        if len(records) != self.sequence:
            raise RuntimeError("Saved call count differs from replayed control flow.")
        return {
            "checkpoint_version": 1,
            "restored_calls_this_process": self.restored,
            "new_calls_this_process": self.saved,
            "total_saved_analysis_or_batch_calls": len(records),
            "recorded_call_seconds": round(sum(float(x["call_seconds"]) for x in records), 3),
            "note": "Replayed actual model results from the same run; pipeline elapsed time after interruption is not comparable to an uninterrupted run. Recorded token counts exclude unrecorded or rejected API responses.",
        }


def evaluator():
    import B3_eval_llm_accuracy5_20b as base
    if (base.MODEL, base.PROVIDER, base.N_RUNS) != (MODEL, PROVIDER, RUNS):
        raise RuntimeError("Unexpected evaluator constants. Expected the original 5-run GPT-OSS-20B script.")
    return base


def worker(run: Path, out: Path, folder: Path):
    """Launch the unmodified original run_experiment CLI with in-process call wrappers."""
    evaluator().check_frozen(run, out)
    if folder.parent != out or folder.name not in {f"run_{i:02d}" for i in range(1, RUNS+1)}:
        raise ValueError("Invalid run directory.")
    sys.path.insert(0, str(Path.cwd()))
    from src.llm.llm_client import LLMClient, IncidentAnalysis, TriageReport, TokenUsage

    sources = [Path("scripts/run_experiment.py"), Path("src/pipeline.py"),
               Path("src/llm/llm_client.py"), Path("src/llm/prompts.py"),
               Path("src/preprocessing/preprocessor.py"),
               Path("src/clustering/temporal_clustering.py"),
               Path("src/clustering/incident_refinement.py"),
               Path("config/optimized_clustering.json")]
    manifest = {
        "version": 1, "run": folder.name, "protocol_sha256": digest(out / "protocol.json"),
        "input_sha256": digest(run / "live_alerts.json"),
        "ground_truth_sha256": digest(run / "live_ground_truth.json"),
        "source_sha256": {str(p): digest(p) for p in sources if p.is_file()},
        "launcher_sha256": digest(Path(__file__)),
        "provider": PROVIDER, "model": MODEL,
    }
    cp = Checkpoint(folder / "llm_checkpoint", manifest, IncidentAnalysis, TriageReport, TokenUsage)
    original_analysis = LLMClient.analyze_cluster
    original_batch = LLMClient.batch_triage

    def analysis(client, alerts_in_cluster, cluster_id="", *args, **kwargs):
        signature = {"alerts": alerts_in_cluster, "cluster_id": cluster_id,
                     "args": args, "kwargs": kwargs}
        return cp.call(client, "incident", str(cluster_id), signature, IncidentAnalysis,
                       lambda: original_analysis(client, alerts_in_cluster, cluster_id, *args, **kwargs))

    def batch(client, incidents, *args, **kwargs):
        signature = {"incidents": [dataclasses.asdict(i) for i in incidents],
                     "args": args, "kwargs": kwargs}
        return cp.call(client, "batch", "batch_triage", signature, TriageReport,
                       lambda: original_batch(client, incidents, *args, **kwargs))

    LLMClient.analyze_cluster = analysis
    LLMClient.batch_triage = batch
    argv = sys.argv
    try:
        sys.argv = ["scripts/run_experiment.py",
                    "--input-file", str(run / "live_alerts.json"),
                    "--ground-truth-file", str(run / "live_ground_truth.json"),
                    "--llm-provider", PROVIDER, "--llm-model", MODEL,
                    "--output-dir", str(folder)]
        runpy.run_path("scripts/run_experiment.py", run_name="__main__")
        report_path = folder / "full_experiment_report.json"
        report = read_json(report_path)
        report["checkpoint_recovery"] = cp.summary()
        atomic_json(report_path, report)
        print("[CHECKPOINT] Complete:", report["checkpoint_recovery"], flush=True)
    finally:
        sys.argv = argv
        LLMClient.analyze_cluster = original_analysis
        LLMClient.batch_triage = original_batch


def run_logged(cmd, log: Path):
    with log.open("a", encoding="utf-8") as f:
        f.write(f"\n===== SESSION {now()} =====\n")
        f.flush()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", bufsize=1)
        try:
            for line in p.stdout:
                print(line, end="", flush=True)
                f.write(line)
                f.flush()
            return p.wait()
        except KeyboardInterrupt:
            p.terminate()
            p.wait()
            raise


def complete_report(folder: Path):
    p = folder / "full_experiment_report.json"
    if not p.exists():
        return False
    try:
        obj = read_json(p)
        return ("proposed_system" in obj and "comparison_summary" in obj
                and "input_file_sha256" in obj)
    except (ValueError, OSError, TypeError):
        return False


def execute(run: Path, out: Path, start: int, end: int, pause: int):
    evaluator().check_frozen(run, out)
    if not 1 <= start <= end <= RUNS or pause < 0:
        raise ValueError("Choose --start/--end within 1–5 and nonnegative pause.")
    with (out / ".checkpoint_runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another checkpoint experiment process is active. Do not run concurrently.")
        for i in range(start, end + 1):
            folder = out / f"run_{i:02d}"
            status_path = folder / "status.json"
            if status_path.exists():
                status = read_json(status_path)
                if status.get("completed"):
                    print(f"{folder.name}: completed previously, preserving.")
                    continue
                if not status.get("checkpoint_enabled") and not complete_report(folder):
                    raise SystemExit(f"{folder.name} is an older incomplete run without checkpoint. Archive it outside run_NN before restarting.")
            else:
                if folder.exists() and any(folder.iterdir()):
                    raise SystemExit(f"{folder.name} exists without a status file; inspect it before continuing.")
                folder.mkdir(exist_ok=True)
                status = {"run": i, "started_utc": now(), "pipeline_exit": None,
                          "verify_exit": None, "completed": False, "checkpoint_enabled": True,
                          "sessions": [], "active_wall_seconds": 0}
            status.setdefault("sessions", [])
            status["checkpoint_enabled"] = True
            session = {"started_utc": now(), "ended_utc": None}
            status["sessions"].append(session)
            atomic_json(status_path, status)
            t0 = time.monotonic()
            print(f"=== RUN {i}/5 (checkpoint enabled) ===", flush=True)
            try:
                # Preserve and verify a complete report, even if process died after export.
                if not complete_report(folder):
                    # Partial/corrupt report is incomplete export; keep it for audit.
                    partial = folder / "full_experiment_report.json"
                    if partial.exists():
                        partial.rename(folder / f"incomplete_report_{time.time_ns()}.json")
                    cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
                           "--run-dir", str(run), "--output-dir", str(out), "worker",
                           "--folder", str(folder)]
                    status["pipeline_exit"] = run_logged(cmd, folder / "pipeline.log")
                    if status["pipeline_exit"] != 0:
                        print("Pipeline interrupted or failed; persisted checkpoints remain. Resume same run after resolving error.")
                        return
                else:
                    print("Complete report already exists; verifying without model calls.")
                status["verify_exit"] = run_logged(
                    [sys.executable, "scripts/verify_llm_run.py", str(run), str(folder),
                     "--provider", PROVIDER], folder / "verification.log")
                # A report with invalid model output remains a recorded attempt; don't cherry-pick.
                status["completed"] = (folder / "llm_validation.json").exists()
                if not status["completed"]:
                    print("Verification output missing; inspect before resuming.")
                    return
            finally:
                session["ended_utc"] = now()
                session["active_wall_seconds"] = round(time.monotonic() - t0, 3)
                status["active_wall_seconds"] = round(status.get("active_wall_seconds", 0)
                                                          + session["active_wall_seconds"], 3)
                status["wall_seconds"] = status["active_wall_seconds"]
                status["ended_utc"] = now()
                atomic_json(status_path, status)
            if i < end:
                log = folder / "pipeline.log"
                content = log.read_text(encoding="utf-8", errors="replace").lower() if log.exists() else ""
                if status.get("verify_exit") != 0 or "http 429" in content or "rate_limit_exceeded" in content:
                    print("Completed attempt recorded. Inspect validation/quota before starting the next run.")
                    return
                print("Completed attempt; waiting before next requested run.", flush=True)
                time.sleep(pause)


def status_view(out: Path):
    for i in range(1, RUNS + 1):
        folder = out / f"run_{i:02d}"
        s = folder / "status.json"
        if not s.exists():
            print(f"run_{i:02d}: not started")
            continue
        record = read_json(s)
        count = len(list((folder / "llm_checkpoint" / "calls").glob("*.json")))
        print(f"run_{i:02d}: completed={record.get('completed')}, checkpoint_calls={count}")
        for p in sorted((folder / "llm_checkpoint" / "calls").glob("*.json")):
            r = read_json(p)
            v = r["result"]
            print(f"  {p.name}: {r['identity']['label']} | provider={v.get('llm_provider', 'batch')} | tokens={r['usage_delta']['total_tokens']}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--start", type=int, required=True)
    r.add_argument("--end", type=int, required=True)
    r.add_argument("--pause", type=int, default=65)
    sub.add_parser("status")
    w = sub.add_parser("worker", help=argparse.SUPPRESS)
    w.add_argument("--folder", type=Path, required=True)
    a = p.parse_args()
    run, out = a.run_dir.resolve(), a.output_dir.resolve()
    if not (out / "protocol.json").is_file():
        raise SystemExit("Frozen protocol missing. Use the existing verified 5-run directory.")
    if a.cmd == "run":
        execute(run, out, a.start, a.end, a.pause)
    elif a.cmd == "status":
        status_view(out)
    else:
        worker(run, out, a.folder.resolve())


if __name__ == "__main__":
    main()
