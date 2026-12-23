from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "common"))
import clean_eval_common as C

PRESETS = {
    "qwen": {
        "temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5,
        "top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": False},
    },
    "gemma4": {
        "temperature": 1.0, "top_p": 0.95,
        "top_k": 64,
        "chat_template_kwargs": {"enable_thinking": False},
    },
    "mistral": {
        "temperature": 0.15, "top_p": 1.0,
        "chat_template_kwargs": {},
    },
    "llama3": {
        "temperature": 0.6, "top_p": 0.9,
        "chat_template_kwargs": {},
    },
}
_EXTRA_KEYS = ("top_k", "min_p", "repetition_penalty", "chat_template_kwargs")


def build_params(preset: str, overrides: dict) -> dict:
    """Turn a preset name plus CLI overrides into an OpenAI-client kwargs dict."""
    cfg = dict(PRESETS[preset])
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    if not cfg.get("chat_template_kwargs"):
        cfg.pop("chat_template_kwargs", None)
    params = {k: v for k, v in cfg.items() if k not in _EXTRA_KEYS}
    extra = {k: cfg[k] for k in _EXTRA_KEYS if k in cfg}
    if extra:
        params["extra_body"] = extra
    return params


_BASE_PARAMS = build_params("qwen", {})   # replaced in main() from --preset
COT_MAX_TOKENS = 1024   # JSON/reasoning rows: room to reason, then emit "answer"
MC_MAX_TOKENS = 16      # bare-letter rows: a letter plus any short preamble

_JSON_FORMAT_RE = __import__("re").compile(r'"reasoning"|JSON object', __import__("re").I)

_lock = threading.Lock()


def is_cot_row(messages: list[dict]) -> bool:
    """True when the prompt asks for the {"reasoning", "answer"} JSON format."""
    txt = " ".join(m.get("content", "") for m in messages if m.get("role") == "system")
    return bool(_JSON_FORMAT_RE.search(txt))


def call_vllm(client, model_name: str, messages: list[dict]) -> tuple[str, int, int]:
    """Call vLLM chat endpoint; return (text, prompt_tokens, completion_tokens)."""
    resp = client.chat.completions.create(
        model=model_name,
        messages=messages,
        max_tokens=COT_MAX_TOKENS if is_cot_row(messages) else MC_MAX_TOKENS,
        **_BASE_PARAMS,
    )
    text = resp.choices[0].message.content or ""
    usage = resp.usage
    return text, (usage.prompt_tokens or 0), (usage.completion_tokens or 0)


def process_task(client, model_name: str, domain: str, task: str,
                 out_dir: Path, workers: int, limit: int, all_rows: bool = False,
                 slice_: str = "post", cap: int = 0) -> dict:
    if all_rows:
        slice_ = "all"
    rows = C.select_eval_rows(domain, task, slice_=slice_, cap=cap)
    if not rows:
        print(f"  [{domain}/{task}] 0 {slice_}-cutoff rows, skipping", flush=True)
        return {"domain": domain, "task": task, "n": 0, "raw": None, "norm": None}

    if limit > 0:
        rows = rows[:limit]
    pred_file = out_dir / f"{domain}__{task}" / "predictions.jsonl"
    done_cids: set = set()
    if pred_file.exists():
        for line in open(pred_file):
            try:
                done_cids.add(C.eval_uid(json.loads(line)))
            except Exception:
                pass
        rows = [r for r in rows if C.eval_uid(r) not in done_cids]
        if not rows:
            # All done — load existing for scoring
            preds = [json.loads(l) for l in open(pred_file) if l.strip()]
            sc = C.score_predictions_full(preds, domain, task)
            f1s = f"{sc['macro_f1']:.3f}" if sc.get("macro_f1") is not None else "  N/A"
            print(f"  [{domain}/{task}] already complete: n={sc['n']} "
                  f"raw={sc['raw']:.3f} norm={sc['norm']:.3f} macroF1={f1s}", flush=True)
            return {"domain": domain, "task": task, **sc}

    pred_file.parent.mkdir(parents=True, exist_ok=True)

    pending_recs: list[dict] = []
    total = len(rows)

    def run_row(row):
        msgs = C.extract_text_messages(row)
        text, pt, ct = call_vllm(client, model_name, msgs)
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
            pending_recs.append(rec)
            with _lock:
                with open(pred_file, "a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done_count += 1
            if done_count % 100 == 0:
                print(f"  [{domain}/{task}] {done_count}/{total + len(done_cids)}", flush=True)

    # Score all predictions (done + new)
    all_preds = [json.loads(l) for l in open(pred_file) if l.strip()]
    sc = C.score_predictions_full(all_preds, domain, task)
    f1s = f"{sc['macro_f1']:.3f}" if sc.get("macro_f1") is not None else "  N/A"
    print(f"  [{domain}/{task}] done: n={sc['n']} raw={sc['raw']:.3f} "
          f"norm={sc['norm']:.3f} macroF1={f1s}", flush=True)
    return {"domain": domain, "task": task, **sc}


def main() -> None:
    global _BASE_PARAMS, MC_MAX_TOKENS, COT_MAX_TOKENS
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--model-tag", default="qwen35_9b_base")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="Rows per task (0=all)")
    ap.add_argument("--domains", default="movie,game,music")
    ap.add_argument("--tasks", default="", help="Comma-sep task subset")
    ap.add_argument("--all-rows", action="store_true",
                    help="Evaluate all test rows, not just post-cutoff slice")
    ap.add_argument("--slice", dest="slice_", default="post",
                    choices=["post", "pre", "all"],
                    help="Which test slice to evaluate (default post-cutoff)")
    ap.add_argument("--cap", type=int, default=0,
                    help="Max rows per task via a seeded random sample (0=all)")
    ap.add_argument("--preset", default="qwen", choices=sorted(PRESETS),
                    help="Per-family sampling defaults (default: qwen)")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--min-p", type=float, default=None)
    ap.add_argument("--presence-penalty", type=float, default=None)
    ap.add_argument("--repetition-penalty", type=float, default=None)
    ap.add_argument("--chat-template-kwargs", default=None,
                    help='JSON dict passed to the server, e.g. \'{"enable_thinking": false}\'')
    ap.add_argument("--mc-max-tokens", type=int, default=MC_MAX_TOKENS,
                    help="Output budget for bare-letter rows")
    ap.add_argument("--cot-max-tokens", type=int, default=COT_MAX_TOKENS,
                    help="Output budget for JSON/reasoning rows")
    args = ap.parse_args()

    _BASE_PARAMS = build_params(args.preset, {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "presence_penalty": args.presence_penalty,
        "repetition_penalty": args.repetition_penalty,
        "chat_template_kwargs": (json.loads(args.chat_template_kwargs)
                                 if args.chat_template_kwargs else None),
    })
    MC_MAX_TOKENS, COT_MAX_TOKENS = args.mc_max_tokens, args.cot_max_tokens
    print(f"preset={args.preset} params={json.dumps(_BASE_PARAMS)} "
          f"mc_max_tokens={MC_MAX_TOKENS} cot_max_tokens={COT_MAX_TOKENS}", flush=True)

    run_dir = Path(args.run_dir)
    out_root = run_dir / "others" / "clean_eval" / args.model_tag
    out_root.mkdir(parents=True, exist_ok=True)

    from openai import OpenAI
    client = OpenAI(base_url=f"http://localhost:{args.port}/v1", api_key="x")
    # Probe server
    try:
        models = client.models.list()
        model_name = models.data[0].id
        print(f"vLLM server at port {args.port}: model={model_name}", flush=True)
    except Exception as e:
        print(f"ERROR: cannot reach vLLM at port {args.port}: {e}", flush=True)
        sys.exit(1)

    domains = args.domains.split(",")
    task_filter = set(args.tasks.split(",")) if args.tasks else set()

    print("Loading content-date lookup tables...", flush=True)
    C._load_movie_dates()
    C._load_game_ts()
    C._load_music_years()
    print(f"  music release years: {len(C._music_years)}", flush=True)

    results = []
    for domain in domains:
        tasks = C.TASKS.get(domain, [])
        if task_filter:
            tasks = [t for t in tasks if t in task_filter]
        for task in tasks:
            print(f"\n[{domain}/{task}]", flush=True)
            res = process_task(client, model_name, domain, task, out_root,
                               workers=args.workers, limit=args.limit,
                               all_rows=args.all_rows, slice_=args.slice_, cap=args.cap)
            results.append(res)

    # Summary
    print("\n" + "=" * 74)
    print(f"{'domain':<8} {'task':<35} {'n':>6} {'raw':>6} {'norm':>6} {'macroF1':>8}")
    print("-" * 74)
    for r in results:
        raw = f"{r['raw']:.3f}" if r.get("raw") is not None else "  N/A"
        nrm = f"{r['norm']:.3f}" if r.get("norm") is not None else "  N/A"
        f1 = f"{r['macro_f1']:.3f}" if r.get("macro_f1") is not None else "   N/A"
        print(f"{r['domain']:<8} {r['task']:<35} {r.get('n',0):>6} {raw:>6} {nrm:>6} {f1:>8}")

    (out_root / "summary.json").write_text(json.dumps(results, indent=2))
    print(f"\nSummary written to {out_root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
