"""Build fine-tuning data for the data/ text-only experiment.
Usage:
  python finetuning/build_ft_data.py --run-dir output/<stamp>
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT / "common"))
import clean_eval_common as C

SEED = 7
TAU = 2.0          # √-rule temperature
VAL_PER_TASK = 80  # validation rows per (domain, task)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def task_key(domain: str, task: str) -> str:
    return f"{domain}__{task}"


def slim_row(row: dict, domain: str, task: str) -> dict:
    """Strip media fields; keep messages + label + meta for SFT."""
    return {
        "messages": row["messages"],
        "label": row.get("label", ""),
        "content_id": str(row.get("content_id", "")),  # str-cast: user tasks use string item_id, others int; mixed types break pyarrow/HF-datasets schema inference
        "domain": domain,
        "task": task,
        "task_key": task_key(domain, task),
    }


def collect_domain(domain: str, split: str) -> dict[str, list[dict]]:
    per_task: dict[str, list[dict]] = {}
    for task in C.TASKS[domain]:
        if C.is_heldout(domain, task):
            continue
        path = C.task_dir(domain, task) / f"{split}.jsonl"
        raw = C.read_jsonl(path)
        no_cutoff = C.is_no_cutoff_task(domain, task)
        kept = []
        for r in raw:
            if no_cutoff:
                r = C.normalize_no_cutoff_row(r)
            else:
                cid = r.get("content_id", "")
                if split in ("train", "val") and not C.is_pre_cutoff(domain, cid):
                    continue
            kept.append(slim_row(r, domain, task))
        per_task[task] = kept
    return per_task


def sqrt_sample(per_task_all: dict[str, list[dict]], tau: float,
                budget: int, rng: random.Random) -> list[dict]:
    """Temperature sampling: target_t ∝ n_t^(1/tau), normalized to budget."""
    keys = sorted(per_task_all)
    n = {k: len(per_task_all[k]) for k in keys}
    w = {k: n[k] ** (1.0 / tau) for k in keys}
    Z = sum(w.values())
    out = []
    for k in keys:
        target = max(1, round(w[k] / Z * budget))
        pool = per_task_all[k]
        if target >= len(pool):
            out.extend(rng.sample(pool, len(pool)) if len(pool) > 0 else [])
        else:
            out.extend(rng.sample(pool, target))
    rng.shuffle(out)
    return out


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--tau", type=float, default=TAU)
    ap.add_argument("--val-per-task", type=int, default=VAL_PER_TASK)
    ap.add_argument("--budget", type=int, default=200_000,
                    help="Target train rows after √-sampling (0=no sampling, use all)")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    run_dir = Path(args.run_dir)
    out_dir = run_dir / "others" / "clean_ft_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    vbt_dir = out_dir / "valid_by_task"
    vbt_dir.mkdir(exist_ok=True)

    print("Building post-cutoff lookups...", flush=True)
    # Force-load all three lookup tables before collecting rows
    for dom in C.TASKS:
        C._load_movie_dates() if dom == "movie" else None
        C._load_game_ts() if dom == "game" else None
        C._load_music_years() if dom == "music" else None

    # ── Collect train rows ───────────────────────────────────────────────────
    print("Collecting train rows...", flush=True)
    all_train: dict[str, list[dict]] = {}  # task_key -> rows
    train_stats: dict[str, dict] = {}

    for domain in C.TASKS:
        per_task = collect_domain(domain, "train")
        for task, rows in per_task.items():
            k = task_key(domain, task)
            all_train[k] = rows
            train_stats[k] = {"domain": domain, "task": task, "n_train_raw": len(rows)}
            print(f"  {k}: {len(rows)} train rows (pre-cutoff)", flush=True)

    # ── √-rule sampling ──────────────────────────────────────────────────────
    total_raw = sum(len(v) for v in all_train.values())
    if args.budget > 0 and total_raw > args.budget:
        print(f"Applying √-sampling: {total_raw} -> ~{args.budget} rows (τ={args.tau})", flush=True)
        train_rows = sqrt_sample(all_train, args.tau, args.budget, rng)
    else:
        print(f"No sampling needed: {total_raw} rows total", flush=True)
        train_rows = []
        for rows in all_train.values():
            train_rows.extend(rows)
        rng.shuffle(train_rows)

    print(f"Final train rows: {len(train_rows)}", flush=True)

    # ── Collect val rows ─────────────────────────────────────────────────────
    print("Collecting val rows...", flush=True)
    all_valid: list[dict] = []
    task_weights: dict[str, int] = {}

    for domain in C.TASKS:
        per_task = collect_domain(domain, "val")
        for task, rows in per_task.items():
            k = task_key(domain, task)
            # Cap to VAL_PER_TASK, stratify randomly
            capped = rng.sample(rows, min(args.val_per_task, len(rows)))
            all_valid.extend(capped)
            task_weights[k] = len(all_train.get(k, []))
            # Write per-task valid file
            vbt_path = vbt_dir / f"{k}.jsonl"
            with open(vbt_path, "w") as f:
                for r in capped:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"  {k}: {len(capped)} val rows", flush=True)

    rng.shuffle(all_valid)
    print(f"Total val rows: {len(all_valid)}", flush=True)

    # ── Held-out leak check ──────────────────────────────────────────────────
    leaked = {r["task_key"] for r in train_rows + all_valid
              if (r["domain"], r["task"]) in C.HELDOUT_TASKS}
    if leaked:
        raise SystemExit(f"ABORT: held-out tasks leaked into train/val: {sorted(leaked)}")
    print(f"Held-out check OK — 0 rows from {len(C.HELDOUT_TASKS)} held-out tasks "
          f"({', '.join(sorted(f'{d}/{t}' for d, t in C.HELDOUT_TASKS))})", flush=True)

    # ── Write outputs ────────────────────────────────────────────────────────
    train_path = out_dir / "train.jsonl"
    with open(train_path, "w") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Written: {train_path}", flush=True)

    valid_path = out_dir / "valid.jsonl"
    with open(valid_path, "w") as f:
        for r in all_valid:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Written: {valid_path}", flush=True)

    (out_dir / "task_weights.json").write_text(json.dumps(task_weights, indent=2))

    # Count sampled rows per key
    sampled_counts: dict[str, int] = collections.Counter(r["task_key"] for r in train_rows)
    for k, v in train_stats.items():
        v["n_train_sampled"] = sampled_counts.get(k, 0)

    stats = {
        "total_train": len(train_rows),
        "total_valid": len(all_valid),
        "tau": args.tau,
        "budget": args.budget,
        "val_per_task": args.val_per_task,
        "seed": args.seed,
        "per_task": train_stats,
    }
    (out_dir / "build_stats.json").write_text(json.dumps(stats, indent=2))
    print("\nBuild stats written to", out_dir / "build_stats.json")

    # Print summary table
    print("\n{:<35} {:>10} {:>10}".format("task_key", "raw", "sampled"))
    print("-" * 58)
    for k in sorted(train_stats):
        v = train_stats[k]
        print("{:<35} {:>10} {:>10}".format(
            k, v["n_train_raw"], sampled_counts.get(k, 0)))


if __name__ == "__main__":
    main()
