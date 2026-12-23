"""Fine-tune Qwen3.5-9B / Qwen3.5-4B (text-only) on the data/ 3-domain benchmark,
via ms-swift's SwiftSft low-level API (swift==4.1.1, native qwen3_5 model+template support).

Recipe:
  Base : Qwen/Qwen3.5-9B or Qwen/Qwen3.5-4B (pure text, no vision/audio), via --model-id
  LoRA : r=16 alpha=32 dropout=0.05 on q_proj/k_proj/v_proj/o_proj
  Opt  : AdamW lr=1e-4 cosine warmup=0.03 weight_decay=0.01 bf16
  Batch: per_device=8, grad_accum=2 -> effective 16
  Loss : ms-swift's default SFT masking (system+user masked, assistant supervised);
         enable_thinking=False so the template's non-thinking prefix is used, matching
         the eval-time enable_thinking=False in evaluation/eval_open_weight.py.
  Val  : per-task per-epoch (MultiCriterionCheckpointer); 3-criterion checkpointer
         (overall / balanced / worst). No early stopping.

Data (from clean_build_ft_data.py, unchanged):
  output/<stamp>/others/clean_ft_data/train.jsonl
  output/<stamp>/others/clean_ft_data/valid_by_task/<dom>__<task>.jsonl
  output/<stamp>/others/clean_ft_data/task_weights.json

Checkpoints (ms-swift native checkpoint-<step> dirs + our best_checkpoints/):
  output/<stamp>/checkpoint/<run_name>/
    checkpoint-<step>/               (LoRA adapter, HF trainer_state.json, optimizer)
    best_checkpoints/{best_overall,best_balanced,best_worst}/

RESUMABLE one epoch at a time:
  --epochs is the FIXED cosine-LR horizon (default 3), constant across resumes.
  --stop-epoch stops cleanly once state.epoch >= stop_epoch. If omitted, it is derived
  automatically as floor(resumed_epoch) + 1 (i.e. "run exactly one more epoch"), so
  finetuning/run_train_epoch.sh can keep calling with --resume-from auto with no
  epoch bookkeeping of its own.

Usage:
  CUDA_VISIBLE_DEVICES=0 python finetuning/train_qwen35.py \
      --run-dir output/<stamp> --model-id Qwen/Qwen3.5-9B --run-name qwen35_9b_ord \
      --sampling ordinary [--resume-from auto] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(PROJECT_ROOT / "common"))
import clean_eval_common as C  # parse_options for answer-VALUE class weighting

import wandb
from swift import TrainerCallback
from swift.pipelines import SwiftSft
from transformers import TrainerControl, TrainerState

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-9B"  # NOTE: no "-Instruct" suffix (that repo 404s)

CFG = {
    "hf_id": DEFAULT_MODEL_ID,
    "run_name": "qwen35_9b_clean_ft",
    "max_length": 1024,       # real max token length is ~810, so this truncates nothing
    "per_device_batch": 8,    # bs8/accum2 keeps the A100 well-utilized while bounding
    "grad_accum": 2,          # the 152k-vocab logit memory spike (bs16 OOMs on long batches)
    "lora": {"r": 16, "alpha": 32, "dropout": 0.05,
             "targets": ["q_proj", "k_proj", "v_proj", "o_proj"]},
    "lr": 1e-4,
    "warmup_ratio": 0.03,
    "weight_decay": 0.01,
    "lr_scheduler": "cosine",
    "seed": 7,
}


# ─── Naming / class-weighted sampling (answer-VALUE balancing within each task) ────

def derive_run_name(model_id: str, sampling: str) -> str:
    """e.g. ('Qwen/Qwen3.5-9B','weighted') -> 'qwen35_9b_wgt'."""
    base = model_id.split("/")[-1].lower().replace(".", "").replace("-", "_")
    return f"{base}_{'wgt' if sampling == 'weighted' else 'ord'}"


def row_answer_value(row: dict) -> str:
    """Recover the answer VALUE (option text) behind the row's (shuffled) label
    letter. Falls back to the bare letter if options can't be parsed."""
    label = str(row.get("label", "")).strip().upper()
    opts = C.parse_options(row.get("messages", []))
    return opts.get(label, label)


def compute_value_weights(rows: list[dict]) -> list[float]:
    """Per-row sampling weight that balances answer-VALUE classes *within* each
    task while preserving each task's √-rule row budget.

    For task t with N_t rows, C_t distinct values, and value v occurring n_{t,v}
    times:  w_i = N_t / (C_t * n_{t,value_i}).
    Then within a task each value-class has total weight N_t/C_t (balanced) and
    the task's total weight is N_t (task proportions unchanged).
    """
    import collections
    tk_of, val_of = [], []
    for r in rows:
        tk = r.get("task_key") or f"{r.get('domain')}__{r.get('task')}"
        tk_of.append(tk)
        val_of.append(row_answer_value(r))
    task_n = collections.Counter(tk_of)
    pair_n = collections.Counter(zip(tk_of, val_of))
    task_classes: dict[str, set] = collections.defaultdict(set)
    for tk, v in zip(tk_of, val_of):
        task_classes[tk].add(v)
    weights = []
    for tk, v in zip(tk_of, val_of):
        weights.append(task_n[tk] / (len(task_classes[tk]) * pair_n[(tk, v)]))
    return weights


class WeightedSamplerMixin:
    """Overrides HF Trainer's default RandomSampler with a WeightedRandomSampler
    built from `_train_weights` (set on the instance before .train()). Falls back
    to the default sampler when no weights are set."""

    _train_weights = None  # type: list[float] | None

    def _get_train_sampler(self, train_dataset=None):
        if self._train_weights is None:
            return super()._get_train_sampler(train_dataset)
        return torch.utils.data.WeightedRandomSampler(
            weights=torch.as_tensor(self._train_weights, dtype=torch.double),
            num_samples=len(self._train_weights),
            replacement=True,
        )


# ─── Resumable per-epoch stop ──────────────────────────────────────────────────

class StopAtEpochCallback(TrainerCallback):
    """Stop training cleanly once state.epoch >= stop_epoch, WITHOUT touching the LR
    schedule horizon (num_train_epochs stays fixed, so cosine still spans the full
    horizon). Each resumed call passes the next integer stop_epoch so the endless
    per-epoch loop (finetuning/run_train_epoch.sh) advances one epoch per call."""

    def __init__(self, stop_epoch: float) -> None:
        self.stop_epoch = float(stop_epoch)

    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        if state.epoch is not None and state.epoch >= self.stop_epoch:
            control.should_training_stop = True
            control.should_save = True       # guarantee a resumable ckpt at the boundary
            control.should_evaluate = True   # refresh best_* at the boundary
            print(f"[stop] reached epoch {state.epoch:.4f} >= {self.stop_epoch} "
                  f"@step{state.global_step} -> stopping (resumable).", flush=True)
        return control


# ─── 3-criterion checkpointer ──────────────────────────────────────────────────

class MultiCriterionCheckpointer(TrainerCallback):
    """At each eval, compute per-task validation loss on the task-balanced valid set,
    derive 3 criteria, log them, and save a separate best adapter for each:
      overall  = train-size-weighted mean of per-task losses (natural distribution)
      balanced = unweighted mean of per-task losses (every task equal)
      worst    = max per-task loss (weakest task)
    No early stopping — this only tracks bests; training runs to the end."""

    def __init__(self, valid_by_task_dir, task_weights, encode_func, best_root, log_path):
        self.tasks = {}
        for fp in sorted(Path(valid_by_task_dir).glob("*.jsonl")):
            dom, task = fp.stem.split("__", 1)
            self.tasks[f"{dom}/{task}"] = [json.loads(l) for l in fp.open()]
        self.weights = task_weights
        self.encode_func = encode_func
        self.best_root = Path(best_root)
        self.best_root.mkdir(parents=True, exist_ok=True)
        self.log_path = Path(log_path)
        self.best = {"overall": float("inf"), "balanced": float("inf"), "worst": float("inf")}
        for crit in self.best:
            info = self.best_root / f"best_{crit}" / "best_info.json"
            if info.exists():
                try:
                    self.best[crit] = float(json.loads(info.read_text())["value"])
                    print(f"[best] resumed {crit} floor = {self.best[crit]:.4f}", flush=True)
                except Exception:
                    pass
        self._guard = False
        self.trainer = None

    def on_evaluate(self, args, state, control, **kwargs):
        if self._guard or self.trainer is None:
            return
        self._guard = True
        try:
            from swift.dataset.utils import LazyLLMDataset
            per = {}
            for task, rows in self.tasks.items():
                if not rows:
                    continue
                ds = LazyLLMDataset(rows, self.encode_func)
                m = self.trainer.evaluate(eval_dataset=ds, metric_key_prefix="pt")
                per[task] = float(m.get("pt_loss", float("nan")))
            losses = {t: v for t, v in per.items() if not math.isnan(v)}
            if not losses:
                return
            balanced = sum(losses.values()) / len(losses)
            worst = max(losses.values())
            wsum = sum(self.weights.get(t, 1) for t in losses) or 1
            overall = sum(self.weights.get(t, 1) * v for t, v in losses.items()) / wsum
            rec = {"step": state.global_step, "overall": round(overall, 5),
                   "balanced": round(balanced, 5), "worst": round(worst, 5),
                   "worst_task": max(losses, key=losses.get), "per_task": per}
            with self.log_path.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if wandb.run is not None:
                wandb.log({"val/overall_loss": overall, "val/balanced_loss": balanced,
                           "val/worst_task_loss": worst}, step=state.global_step)
            for crit, val in (("overall", overall), ("balanced", balanced), ("worst", worst)):
                if val < self.best[crit]:
                    self.best[crit] = val
                    d = self.best_root / f"best_{crit}"
                    self.trainer.save_model(str(d))
                    (d / "best_info.json").write_text(json.dumps(
                        {"criterion": crit, "value": val, "step": state.global_step}))
                    print(f"[best] {crit} -> {val:.4f} @step{state.global_step}", flush=True)
            print(f"[val] step{state.global_step} overall={overall:.4f} "
                  f"balanced={balanced:.4f} worst={worst:.4f}", flush=True)
        except Exception as e:
            import traceback
            print(f"[MultiCriterion] eval failed (non-fatal): {e}", flush=True)
            traceback.print_exc()
        finally:
            self._guard = False


def verify_answer_letter_unmasked(train_dataset, template, n: int = 6) -> None:
    """Masking guard: the supervised (label != -100) tokens of a training row must
    decode to a short answer letter. Aborts only if the MAJORITY of sampled rows
    fail (a systemic masking bug), not on a single overflow/truncation."""
    rng = random.Random(123)
    idxs = rng.sample(range(len(train_dataset)), min(n, len(train_dataset)))
    tok = template.tokenizer
    print("\n[verify] checking answer-letter masking on random train examples...\n", flush=True)
    failures = 0
    for i in idxs:
        ex = train_dataset[i]
        input_ids = list(ex.get("input_ids") or [])
        labels = list(ex.get("labels") or [])
        kept_ids = [tid for tid, lab in zip(input_ids, labels) if lab != -100]
        clean = tok.decode(kept_ids, skip_special_tokens=True).strip()
        # With enable_thinking=false the Qwen3.5 template still supervises an empty
        # `<think></think>` scaffold before the letter (consistent with the eval-time
        # template). Strip that scaffold before checking the answer is a bare letter.
        core = clean.replace("<think>", "").replace("</think>", "").strip()
        ok = core in ("A", "B", "C", "D")
        print(f"  example {i}: kept={len(kept_ids):4d} clean={clean!r} core={core!r} ok={ok}", flush=True)
        failures += int(not ok)
    if failures > len(idxs) // 2:
        raise SystemExit(f"[verify] FAILED: {failures}/{len(idxs)} rows mis-masked (systemic). Aborting.")
    print(f"\n[verify] PASSED: {len(idxs)-failures}/{len(idxs)} rows correctly supervise the answer "
          f"letter (prompt masked).\n", flush=True)


# ─── Resume helpers ─────────────────────────────────────────────────────────────

def resolve_resume_dir(ckpt_root: Path, resume_from: str) -> str:
    if not resume_from:
        return ""
    if resume_from != "auto":
        return resume_from
    eps = sorted(ckpt_root.glob("checkpoint-*"),
                key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1)
    if not eps:
        print("[resume] auto: no checkpoint-* found, starting fresh", flush=True)
        return ""
    resume_dir = str(eps[-1])
    print(f"[resume] auto-detected latest checkpoint: {resume_dir}", flush=True)
    return resume_dir


def resumed_epoch_floor(resume_dir: str) -> float:
    """Read state.epoch from a HF checkpoint's trainer_state.json (0.0 if absent)."""
    if not resume_dir:
        return 0.0
    ts_path = Path(resume_dir) / "trainer_state.json"
    if not ts_path.exists():
        return 0.0
    try:
        return float(json.loads(ts_path.read_text()).get("epoch", 0.0))
    except Exception:
        return 0.0


# ─── swift arg construction ────────────────────────────────────────────────────

def build_swift_args(run_dir: Path, output_dir: Path, dry_run: bool,
                     resume_from: str, num_epochs: float, val_every: int) -> list[str]:
    data_dir = run_dir / "others" / "clean_ft_data"
    os.environ["USE_HF"] = "1"
    args = [
        "--model", CFG["hf_id"], "--use_hf", "true",
        "--dataset", str(data_dir / "train.jsonl"),
        "--val_dataset", str(data_dir / "valid.jsonl"),
        "--output_dir", str(output_dir),
        "--num_train_epochs", str(num_epochs),
        "--per_device_train_batch_size", str(CFG["per_device_batch"]),
        "--per_device_eval_batch_size", str(CFG["per_device_batch"]),
        "--gradient_accumulation_steps", str(CFG["grad_accum"]),
        "--learning_rate", str(CFG["lr"]),
        "--lr_scheduler_type", CFG["lr_scheduler"],
        "--warmup_ratio", str(CFG["warmup_ratio"]),
        "--weight_decay", str(CFG["weight_decay"]),
        "--max_grad_norm", "1.0",
        "--max_length", str(CFG["max_length"]),
        "--truncation_strategy", "right",
        "--enable_thinking", "false",  # matches eval-time enable_thinking=False
        "--tuner_type", "lora",
        "--lora_rank", str(CFG["lora"]["r"]),
        "--lora_alpha", str(CFG["lora"]["alpha"]),
        "--lora_dropout", str(CFG["lora"]["dropout"]),
        "--target_modules", *CFG["lora"]["targets"],
        "--gradient_checkpointing", "true",
        # NO early stopping; keep checkpoints; bests handled by MultiCriterionCheckpointer.
        "--save_strategy", "steps", "--save_steps", str(val_every), "--save_total_limit", "100",
        "--eval_strategy", "steps", "--eval_steps", str(val_every),
        "--load_best_model_at_end", "false",
        "--lazy_tokenize", "true",
        "--logging_steps", "10", "--report_to", "wandb",
        "--bf16", "true", "--seed", str(CFG["seed"]),
        "--dataloader_num_workers", "8",
        "--run_name", CFG["run_name"],
    ]
    if dry_run:
        args += ["--max_steps", "10", "--save_steps", "10", "--eval_steps", "10"]
    if resume_from:
        args += ["--resume_from_checkpoint", resume_from]
    return args


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--epochs", type=float, default=3,
                    help="TOTAL planned epochs = the cosine-LR horizon (kept constant "
                         "across resume stages so the schedule stays coherent)")
    ap.add_argument("--stop-epoch", type=float, default=0.0,
                    help="Stop cleanly once epoch >= this. 0 (default) = auto: "
                         "floor(resumed_epoch) + 1, i.e. run exactly one more epoch.")
    ap.add_argument("--dry-run", action="store_true", help="10 steps smoke test")
    ap.add_argument("--resume-from", default="",
                    help="Checkpoint dir to resume from, or 'auto' to pick the latest "
                         "checkpoint-<step> under this run's checkpoint dir.")
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID,
                    help="HF model id (e.g. Qwen/Qwen3.5-9B or Qwen/Qwen3.5-4B)")
    ap.add_argument("--run-name", default="",
                    help="Checkpoint subdir name (default derived from model id + sampling)")
    ap.add_argument("--sampling", choices=["ordinary", "weighted"], default="ordinary",
                    help="ordinary=uniform shuffle; weighted=balance answer-VALUE classes within each task")
    ap.add_argument("--val-steps", type=int, default=0,
                    help="Run validation every N optimizer steps. 0=auto (~12 evals/epoch).")
    ap.add_argument("--per-device-batch", type=int, default=CFG["per_device_batch"])
    ap.add_argument("--grad-accum", type=int, default=CFG["grad_accum"])
    ap.add_argument("--max-length", type=int, default=CFG["max_length"])
    ap.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "ecp-bench"))
    ap.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY", ""))
    args = ap.parse_args()

    CFG["hf_id"] = args.model_id
    CFG["per_device_batch"] = args.per_device_batch
    CFG["grad_accum"] = args.grad_accum
    CFG["max_length"] = args.max_length
    CFG["run_name"] = args.run_name or derive_run_name(args.model_id, args.sampling)
    print(f"Model: {CFG['hf_id']} | run_name: {CFG['run_name']} | sampling: {args.sampling}", flush=True)

    run_dir = Path(args.run_dir)
    ft_data = run_dir / "others" / "clean_ft_data"
    ckpt_root = run_dir / "checkpoint" / CFG["run_name"]
    best_root = ckpt_root / "best_checkpoints"
    log_dir = run_dir / "log"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    if not (ft_data / "train.jsonl").exists():
        raise SystemExit(f"missing {ft_data/'train.jsonl'} — run finetuning/build_ft_data.py first")

    # ── W&B: one resumable run per run_name (env-var based; HF Trainer auto-inits) ──
    os.environ["WANDB_PROJECT"] = args.wandb_project
    if args.wandb_entity:
        os.environ["WANDB_ENTITY"] = args.wandb_entity
    os.environ["WANDB_NAME"] = CFG["run_name"]
    os.environ["WANDB_RESUME"] = "allow"
    rid_file = ckpt_root / "wandb_run_id.txt"
    if rid_file.exists():
        run_id = rid_file.read_text().strip()
    else:
        run_id = wandb.util.generate_id()
        rid_file.write_text(run_id)
    os.environ["WANDB_RUN_ID"] = run_id
    print(f"[wandb] project={args.wandb_project} name={CFG['run_name']} id={run_id}", flush=True)

    random.seed(CFG["seed"])
    torch.manual_seed(CFG["seed"])

    # ── Resolve resume + stop-epoch (auto = one more epoch than the resumed state) ──
    resume_dir = resolve_resume_dir(ckpt_root, args.resume_from)
    if args.stop_epoch > 0:
        stop_epoch = args.stop_epoch
    else:
        stop_epoch = math.floor(resumed_epoch_floor(resume_dir)) + 1.0
    print(f"[sched] resume={resume_dir or '(fresh)'} stop_epoch={stop_epoch} "
          f"horizon_epochs={args.epochs}", flush=True)

    # ── val cadence: auto -> ~12 evals/epoch, computed from the raw train row count ──
    if args.val_steps > 0:
        val_every = args.val_steps
    else:
        n_train = sum(1 for _ in open(ft_data / "train.jsonl"))
        steps_per_epoch = math.ceil(n_train / (CFG["per_device_batch"] * CFG["grad_accum"]))
        val_every = max(1, steps_per_epoch // 12)
    print(f"Validation cadence: every {val_every} steps", flush=True)

    swift_args = build_swift_args(run_dir, ckpt_root, args.dry_run, resume_dir,
                                  args.epochs, val_every)

    sft_pipeline = SwiftSft(swift_args)
    sft_args = sft_pipeline.args
    train_dataset, val_dataset = sft_pipeline._prepare_dataset()
    sft_args.save_args()
    verify_answer_letter_unmasked(train_dataset, sft_pipeline.template, n=3)

    sft_pipeline.model = sft_pipeline.prepare_model(
        sft_args, sft_pipeline.model, template=sft_pipeline.template, train_dataset=train_dataset)

    from swift.trainers import TrainerFactory
    trainer_cls = TrainerFactory.get_trainer_cls(sft_args)
    if args.sampling == "weighted":
        trainer_cls = type("WeightedSFTTrainer", (WeightedSamplerMixin, trainer_cls), {})

    trainer = trainer_cls(
        model=sft_pipeline.model, args=sft_args.training_args, template=sft_pipeline.template,
        train_dataset=train_dataset, eval_dataset=val_dataset,
        **sft_pipeline._get_trainer_kwargs())

    if args.sampling == "weighted":
        # Per-task value weights MUST come from the raw jsonl: ms-swift's
        # dataset.to_list() drops task_key/domain, which collapses compute_value_weights
        # into a single global bucket (weights ~7 instead of the correct per-task ~2009).
        # ms-swift loads --dataset in file order, so jsonl line i aligns with train_dataset[i].
        raw_rows = [json.loads(l) for l in open(ft_data / "train.jsonl") if l.strip()]
        if len(raw_rows) != len(train_dataset):
            raise SystemExit(f"[weighted] row-count mismatch: jsonl={len(raw_rows)} "
                             f"train_dataset={len(train_dataset)} — sampler weights would misalign.")
        weights = compute_value_weights(raw_rows)
        import statistics
        print(f"[weighted] value-balanced sampler (per-task): n={len(weights)} "
              f"min={min(weights):.3f} max={max(weights):.3f} "
              f"mean={statistics.fmean(weights):.3f}", flush=True)
        trainer._train_weights = weights

    # 3-criterion best-checkpoint tracker (overall / balanced / worst-task).
    task_weights = json.loads((ft_data / "task_weights.json").read_text())
    cb = MultiCriterionCheckpointer(
        valid_by_task_dir=ft_data / "valid_by_task",
        task_weights=task_weights,
        encode_func=sft_pipeline.template.encode,
        best_root=best_root,
        log_path=log_dir / f"val_criterion_{CFG['run_name']}.jsonl")
    cb.trainer = trainer
    trainer.add_callback(cb)

    if not args.dry_run:
        trainer.add_callback(StopAtEpochCallback(stop_epoch=stop_epoch))
        print(f"[stop] StopAtEpochCallback armed at epoch {stop_epoch}", flush=True)

    trainer.train(resume_from_checkpoint=resume_dir or None)

    print(f"\nStage complete (stopped at epoch {stop_epoch} of {args.epochs} total horizon).",
          flush=True)
    print(f"Best checkpoints in: {best_root}", flush=True)


if __name__ == "__main__":
    main()
