from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "common"))
import clean_eval_common as C

MODEL_TAG = "gpt55"
_lock = threading.Lock()


def load_cfg() -> dict:
    cfg = {}
    for line in (ROOT / "config.ini").read_text().splitlines():
        m = re.match(r"\s*([A-Za-z0-9_]+)\s*=\s*(.*)", line)
        if m:
            cfg[m.group(1)] = m.group(2).strip()
    return cfg


def make_client(cfg: dict):
    from openai import AzureOpenAI
    u = urlparse(cfg["OPENAI_ENDPOINT"])
    base = f"{u.scheme}://{u.netloc}"
    client = AzureOpenAI(
        api_key=cfg["OPENAI_API_KEY"],
        api_version=cfg.get("OPENAI_API_VERSION", "2025-04-01-preview"),
        azure_endpoint=base,
        timeout=120.0,
        max_retries=8,
    )
    deploy = cfg.get("OPENAI_DEPLOY_NAME", "gpt-5.5")
    return client, deploy


def call_gpt(client, deploy: str, messages: list[dict],
             max_tokens: int = 4096) -> tuple[str, int, int]:
    """Call Azure GPT-5.5 with exponential backoff."""
    delay = 2.0
    for attempt in range(10):
        try:
            resp = client.chat.completions.create(
                model=deploy,
                messages=messages,
                max_completion_tokens=max_tokens,
                temperature=1.0,
            )
            text = resp.choices[0].message.content or ""
            usage = resp.usage
            return text, (usage.prompt_tokens or 0), (usage.completion_tokens or 0)
        except Exception as e:
            if attempt == 9:
                raise
            if "rate" in str(e).lower() or "429" in str(e):
                time.sleep(delay)
                delay = min(delay * 2, 120)
            else:
                time.sleep(2.0)
    return "", 0, 0


def process_task(client, deploy: str, domain: str, task: str,
                 out_dir: Path, workers: int, limit: int,
                 max_tokens: int = 4096, slice_: str = "post", cap: int = 0) -> dict:
    rows = C.select_eval_rows(domain, task, slice_=slice_, cap=cap)
    if not rows:
        return {"domain": domain, "task": task, "n": 0, "raw": None, "norm": None}
    if limit > 0:
        rows = rows[:limit]

    pred_file = out_dir / f"{domain}__{task}" / "predictions.jsonl"
    done_cids: set = set()
    if pred_file.exists():
        for line in open(pred_file):
            try:
                # eval_uid, not content_id: ids repeat within a task and keying on
                # them silently dropped 119 genuinely distinct test questions.
                done_cids.add(C.eval_uid(json.loads(line)))
            except Exception:
                pass
        rows = [r for r in rows if C.eval_uid(r) not in done_cids]
        if not rows:
            preds = [json.loads(l) for l in open(pred_file) if l.strip()]
            sc = C.score_predictions(preds)
            print(f"  [{domain}/{task}] already complete: n={sc['n']} "
                  f"raw={sc['raw']:.3f} norm={sc['norm']:.3f}", flush=True)
            return {"domain": domain, "task": task, **sc}

    pred_file.parent.mkdir(parents=True, exist_ok=True)
    total = len(rows) + len(done_cids)

    def run_row(row):
        msgs = C.extract_text_messages(row)
        text, pt, ct = call_gpt(client, deploy, msgs, max_tokens=max_tokens)
        return C.make_pred_record(row, text, pt, ct)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_row, r): r for r in rows}
        done_count = len(done_cids)
        for fut in as_completed(futures):
            try:
                rec = fut.result()
            except Exception as e:
                row = futures[fut]
                rec = C.make_pred_record(row, "", 0, 0)
                print(f"  [warn] {domain}/{task} cid={row.get('content_id')} error: {e}", flush=True)
            with _lock:
                with open(pred_file, "a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done_count += 1
            if done_count % 100 == 0:
                print(f"  [{domain}/{task}] {done_count}/{total}", flush=True)

    all_preds = [json.loads(l) for l in open(pred_file) if l.strip()]
    sc = C.score_predictions(all_preds)
    print(f"  [{domain}/{task}] done: n={sc['n']} raw={sc['raw']:.3f} norm={sc['norm']:.3f}", flush=True)
    return {"domain": domain, "task": task, **sc}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=4096,
                    help="max_completion_tokens. GPT-5.5 is a reasoning model: on hard rows it\ncan spend the whole budget on internal reasoning and return EMPTY visible content\n(completion_tokens==cap, text==''), which then scores as wrong. Raise for those rows.")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--domains", default="movie,game,music")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--slice", dest="slice_", default="post",
                    choices=["post", "pre", "all"],
                    help="Which test slice to evaluate (default post-cutoff)")
    ap.add_argument("--cap", type=int, default=0,
                    help="Max rows per task via a seeded random sample (0=all)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    out_root = run_dir / "others" / "clean_eval" / MODEL_TAG
    out_root.mkdir(parents=True, exist_ok=True)

    cfg = load_cfg()
    client, deploy = make_client(cfg)
    print(f"Azure GPT endpoint: {cfg['OPENAI_ENDPOINT']}  deploy={deploy}", flush=True)

    print("Loading post-cutoff lookup tables...", flush=True)
    C._load_movie_dates()
    C._load_game_ts()
    C._load_music_years()

    domains = args.domains.split(",")
    task_filter = set(args.tasks.split(",")) if args.tasks else set()
    results = []
    for domain in domains:
        tasks = C.TASKS.get(domain, [])
        if task_filter:
            tasks = [t for t in tasks if t in task_filter]
        for task in tasks:
            print(f"\n[{domain}/{task}]", flush=True)
            res = process_task(client, deploy, domain, task, out_root,
                               workers=args.workers, limit=args.limit,
                               max_tokens=args.max_tokens,
                               slice_=args.slice_, cap=args.cap)
            results.append(res)

    print("\n" + "=" * 65)
    print(f"{'domain':<8} {'task':<35} {'n':>6} {'raw':>6} {'norm':>6}")
    print("-" * 65)
    for r in results:
        raw = f"{r['raw']:.3f}" if r.get("raw") is not None else "  N/A"
        nrm = f"{r['norm']:.3f}" if r.get("norm") is not None else "  N/A"
        print(f"{r['domain']:<8} {r['task']:<35} {r.get('n',0):>6} {raw:>6} {nrm:>6}")

    (out_root / "summary.json").write_text(json.dumps(results, indent=2))
    print(f"\nSummary written to {out_root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
