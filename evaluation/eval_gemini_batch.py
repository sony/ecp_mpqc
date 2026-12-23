from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "common"))
import clean_eval_common as C

DEFAULT_MODEL = "gemini-3.1-pro-preview"
DEFAULT_TAG = "gemini31pro"
POLL_INTERVAL = 60  # seconds between status polls
MAX_TOKENS = 4096


def load_gemini_key() -> str:
    for line in (ROOT / "config.ini").read_text().splitlines():
        m = re.match(r"\s*GEMINI_API_KEY\s*=\s*(.*)", line)
        if m:
            return m.group(1).strip()
    raise RuntimeError("GEMINI_API_KEY not found in config.ini")


def make_client():
    import google.genai as genai
    return genai.Client(api_key=load_gemini_key())


def get_gtypes():
    import google.genai.types as gtypes
    return gtypes


# ── Phase 1: Build request JSONL files ────────────────────────────────────────

def build_requests(state_dir: Path, domains: list[str], limit: int,
                   tasks_filter: set | None = None,
                   slice_: str = "post", cap: int = 0,
                   skip_existing_root: Path | None = None) -> dict[str, Path]:
    req_dir = state_dir / "requests"
    km_dir = state_dir / "keymaps"
    req_dir.mkdir(parents=True, exist_ok=True)
    km_dir.mkdir(parents=True, exist_ok=True)

    print("Loading post-cutoff lookup tables...", flush=True)
    C._load_movie_dates()
    C._load_game_ts()
    C._load_music_years()

    domain_files: dict[str, Path] = {}
    for domain in domains:
        out_path = req_dir / f"{domain}.jsonl"
        km_path = km_dir / f"{domain}.json"
        if out_path.exists() and km_path.exists():
            print(f"  {domain}: requests already built, skipping", flush=True)
            domain_files[domain] = out_path
            continue

        keymap: dict[str, dict] = {}
        n_rows = 0
        with open(out_path, "w") as fout:
            for task in C.TASKS.get(domain, []):
                if tasks_filter and task not in tasks_filter:
                    continue
                rows = C.select_eval_rows(domain, task, slice_=slice_, cap=cap)
                if not rows:
                    print(f"    [{domain}/{task}] 0 {slice_}-cutoff rows, skipping", flush=True)
                    continue
                if skip_existing_root is not None:
                    pf = skip_existing_root / f"{domain}__{task}" / "predictions.jsonl"
                    done = set()
                    if pf.exists():
                        for line in open(pf):
                            if line.strip():
                                done.add(C.eval_uid(json.loads(line)))
                    if done:
                        before = len(rows)
                        rows = [r for r in rows if C.eval_uid(r) not in done]
                        print(f"    [{domain}/{task}] skip-existing: {before} -> "
                              f"{len(rows)} rows", flush=True)
                    if not rows:
                        continue
                if limit > 0:
                    rows = rows[:limit]
                for row in rows:
                    msgs = C.extract_text_messages(row)
                    cid = str(row.get("content_id", ""))
                    # Key on eval_uid: content_id repeats within a task, and a repeated
                    # key here made the second row overwrite the first in the keymap.
                    uid = C.eval_uid(row)
                    key = f"{domain}__{task}__{uid}"

                    sys_text = next((m["content"] for m in msgs if m["role"] == "system"), "")
                    user_text = next((m["content"] for m in msgs if m["role"] == "user"), "")

                    req = {
                        "key": key,
                        "request": {
                            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
                            "generationConfig": {
                                "maxOutputTokens": MAX_TOKENS,
                                "temperature": 1.0,
                                "topP": 0.95,
                            },
                        },
                    }
                    if sys_text:
                        req["request"]["systemInstruction"] = {
                            "parts": [{"text": sys_text}]
                        }

                    fout.write(json.dumps(req, ensure_ascii=False) + "\n")
                    keymap[key] = {
                        "cid": cid,
                        "uid": uid,
                        "task": task,
                        "label": row.get("gold_letter", row.get("label", "")),
                        "system": sys_text,
                        "user": user_text,
                    }
                    n_rows += 1

        km_path.write_text(json.dumps(keymap, ensure_ascii=False))
        print(f"  {domain}: {n_rows} requests -> {out_path}", flush=True)
        domain_files[domain] = out_path

    return domain_files


# ── Phase 2: Submit batch jobs ────────────────────────────────────────────────

def submit_jobs(state_dir: Path, domain_files: dict[str, Path], model: str) -> dict[str, str]:
    client = make_client()
    gtypes = get_gtypes()

    jobs_file = state_dir / "jobs.json"
    jobs: dict[str, str] = {}
    if jobs_file.exists():
        jobs = json.loads(jobs_file.read_text())

    for domain, path in domain_files.items():
        if domain in jobs:
            print(f"  {domain}: already submitted -> {jobs[domain]}", flush=True)
            continue

        size_kb = path.stat().st_size // 1024
        print(f"  Uploading {path.name} ({size_kb} KB)...", flush=True)
        up = client.files.upload(
            file=str(path),
            config=gtypes.UploadFileConfig(
                mime_type="application/jsonl",
                display_name=f"clean_eval_{domain}_in",
            ),
        )
        print(f"    uploaded file: {up.name}", flush=True)

        job = client.batches.create(
            model=model,
            src=up.name,
            config=gtypes.CreateBatchJobConfig(
                display_name=f"clean_eval_{domain}_{DEFAULT_TAG}",
            ),
        )
        jobs[domain] = job.name
        jobs_file.write_text(json.dumps(jobs, indent=2))
        print(f"  {domain}: submitted job {job.name}", flush=True)

    return jobs


# ── Phase 3: Poll + collect ───────────────────────────────────────────────────

def job_state(client, job_name: str) -> str:
    return str(client.batches.get(name=job_name).state).split(".")[-1].strip("'>")


def collect_results(
    state_dir: Path,
    jobs: dict[str, str],
    model_tag: str,
    run_dir: Path,
) -> None:
    client = make_client()
    results_dir = state_dir / "results"
    results_dir.mkdir(exist_ok=True)
    out_root = run_dir / "others" / "clean_eval" / model_tag
    summary: list[dict] = []

    # Poll until all jobs done
    pending = set(jobs.keys())
    while pending:
        still_pending = set()
        for domain in list(pending):
            state = job_state(client, jobs[domain])
            print(f"  {domain} ({jobs[domain]}): {state}", flush=True)
            if state in ("JOB_STATE_SUCCEEDED", "SUCCEEDED"):
                pass  # will collect below
            elif state in ("JOB_STATE_FAILED", "FAILED", "JOB_STATE_CANCELLED", "CANCELLED"):
                print(f"  ERROR: {domain} job failed/cancelled!", flush=True)
            else:
                still_pending.add(domain)
        pending = still_pending
        if pending:
            print(f"  Waiting {POLL_INTERVAL}s ({len(pending)} jobs pending)...", flush=True)
            time.sleep(POLL_INTERVAL)

    # Download and score each domain
    for domain, job_name in jobs.items():
        km_path = state_dir / "keymaps" / f"{domain}.json"
        if not km_path.exists():
            print(f"  [warn] no keymap for {domain}, skipping", flush=True)
            continue
        keymap: dict[str, dict] = json.loads(km_path.read_text())

        result_path = results_dir / f"{domain}.jsonl"
        if not result_path.exists():
            state = job_state(client, job_name)
            if state not in ("JOB_STATE_SUCCEEDED", "SUCCEEDED"):
                print(f"  [warn] {domain} job not succeeded (state={state}), skipping", flush=True)
                continue
            dest = client.batches.get(name=job_name).dest
            print(f"  Downloading {domain} results from {dest.file_name}...", flush=True)
            raw = client.files.download(file=dest.file_name)
            txt = raw.decode() if isinstance(raw, bytes) else raw
            result_path.write_text(txt)

        print(f"  Parsing {result_path}...", flush=True)
        per_task: dict[str, list[dict]] = {}
        n_seen = n_err = 0
        err_samples: list[str] = []
        for line in result_path.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            key = d.get("key", "")
            meta = keymap.get(key)
            if not meta:
                continue
            n_seen += 1

            if d.get("error") or not (d.get("response") or {}).get("candidates"):
                n_err += 1
                if len(err_samples) < 3:
                    e = d.get("error") or {}
                    err_samples.append(e.get("message") or "empty response (no candidates)")
                continue

            # Extract text from response
            text = ""
            pt = ct = 0
            resp = d.get("response") or {}
            cands = resp.get("candidates") or []
            if cands:
                for part in (cands[0].get("content", {}).get("parts") or []):
                    if "text" in part:
                        text += part["text"]
            um = resp.get("usageMetadata") or {}
            pt = int(um.get("promptTokenCount", 0) or 0)
            ct = int(um.get("candidatesTokenCount", 0) or 0)
            row_like = {
                "content_id": meta["cid"],
                "_eval_uid": meta.get("uid", meta["cid"]),
                "messages": [
                    {"role": "system", "content": meta["system"]},
                    {"role": "user", "content": meta["user"]},
                ],
                "label": meta["label"],
            }
            rec = C.make_pred_record(row_like, text, pt, ct)
            rec.update({
                "domain": domain,
                "task": meta["task"],
                "model": model_tag,
                "input_system": meta["system"],
                "input_user": meta["user"],
            })
            per_task.setdefault(meta["task"], []).append(rec)

        if n_err:
            pct = 100.0 * n_err / max(n_seen, 1)
            print(f"  [warn] {domain}: {n_err}/{n_seen} rows ({pct:.1f}%) returned an API "
                  f"error and were DROPPED, not scored as wrong.", flush=True)
            for s in err_samples:
                print(f"         e.g. {s}", flush=True)
            if pct > 5.0 and n_seen >= 20:
                raise SystemExit(
                    f"ABORT: {pct:.1f}% of {domain} rows failed for model_tag={model_tag}. "
                    f"Refusing to write a summary built from a mostly-failed run -- it would "
                    f"look like a real (very low) score. Fix the cause and re-run."
                )

        for task, records in per_task.items():
            task_out = out_root / f"{domain}__{task}"
            pf = task_out / "predictions.jsonl"
            merged: dict[str, dict] = {}
            if pf.exists():
                for line in open(pf):
                    if line.strip():
                        r = json.loads(line)
                        merged[C.eval_uid(r)] = r
            n_before = len(merged)
            for r in records:
                merged[C.eval_uid(r)] = r
            records = list(merged.values())
            if n_before:
                print(f"  [{domain}/{task}] merged {n_before} existing + "
                      f"{len(per_task[task])} new -> {len(records)} rows", flush=True)
            C.write_predictions(task_out, records)
            sc = C.score_predictions_full(records, domain, task)
            f1s = f"{sc['macro_f1']:.3f}" if sc.get("macro_f1") is not None else "  N/A"
            print(
                f"  [{domain}/{task}] n={sc['n']} raw={sc['raw']:.3f} "
                f"norm={sc['norm']:.3f} macroF1={f1s}",
                flush=True,
            )
            summary.append({"domain": domain, "task": task, **sc})

    # Every other runner writes summary.json; this one used to not.
    summary.sort(key=lambda r: (r["domain"], r["task"]))
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDone. Predictions under {out_root}", flush=True)
    print(f"Summary written to {out_root / 'summary.json'}", flush=True)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--phase", choices=["build", "submit", "collect", "all"], default="all")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--model-tag", default=DEFAULT_TAG)
    ap.add_argument("--domains", default="movie,game,music")
    ap.add_argument("--limit", type=int, default=0, help="Rows per task (0=all, for dry-runs)")
    ap.add_argument("--tasks", default="", help="Comma-sep task subset (default: all tasks per domain)")
    ap.add_argument("--slice", dest="slice_", default="post",
                    choices=["post", "pre", "all"],
                    help="Which test slice to evaluate (default post-cutoff)")
    ap.add_argument("--cap", type=int, default=0,
                    help="Max rows per task via a seeded random sample (0=all)")
    ap.add_argument("--state-suffix", default="",
                    help="Suffix for the batch state dir, e.g. '_gap'. Use for a top-up run "
                         "so the original run's requests/keymaps/jobs/results stay intact "
                         "(the per-domain build guard is keyed on those files existing).")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Only request rows that have no prediction yet in the target "
                         "model-tag dir. Requires a merging collect (this script does that).")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    state_dir = run_dir / "others" / f"clean_eval_gemini_batch_{args.model_tag}{args.state_suffix}"
    state_dir.mkdir(parents=True, exist_ok=True)

    domains = args.domains.split(",")
    tasks_filter = set(t for t in args.tasks.split(",") if t) or None
    domain_files: dict[str, Path] = {}
    jobs: dict[str, str] = {}

    if args.phase in ("build", "all"):
        print("=== Phase 1: Build requests ===", flush=True)
        skip_root = (run_dir / "others" / "clean_eval" / args.model_tag
                     if args.skip_existing else None)
        domain_files = build_requests(state_dir, domains, args.limit, tasks_filter,
                                      slice_=args.slice_, cap=args.cap,
                                      skip_existing_root=skip_root)

    if args.phase in ("submit", "all"):
        if not domain_files:
            for d in domains:
                p = state_dir / "requests" / f"{d}.jsonl"
                if p.exists():
                    domain_files[d] = p
        print("=== Phase 2: Submit batch jobs ===", flush=True)
        jobs = submit_jobs(state_dir, domain_files, args.model)

    if args.phase in ("collect", "all"):
        if not jobs:
            jf = state_dir / "jobs.json"
            if jf.exists():
                jobs = json.loads(jf.read_text())
        print("=== Phase 3: Collect results ===", flush=True)
        collect_results(state_dir, jobs, args.model_tag, run_dir)

    print("Script complete.", flush=True)


if __name__ == "__main__":
    main()
