#!/usr/bin/env python3
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
task_dirs = sorted(p for p in root.iterdir() if (p / "predictions.jsonl").exists())
if not task_dirs:
    raise SystemExit(f"no predictions under {root}")

tot = unparsed = think = correct = 0
samples = []
per_task = []
for d in task_dirs:
    n = u = th = c = 0
    for line in open(d / "predictions.jsonl"):
        if not line.strip():
            continue
        r = json.loads(line)
        n += 1
        if not r.get("model_answer_letter"):
            u += 1
            if len(samples) < 5:
                samples.append((d.name, repr(r.get("model_output_full", ""))[:200]))
        if "<think" in (r.get("model_output_full") or ""):
            th += 1
        c += int(r.get("score") or 0)
    per_task.append((d.name, n, u, th, c / n if n else 0.0))
    tot += n; unparsed += u; think += th; correct += c

print(f"{'task':<38} {'n':>6} {'unparsed':>9} {'<think>':>8} {'acc':>7}")
for name, n, u, th, acc in per_task:
    print(f"{name:<38} {n:>6} {u:>9} {th:>8} {acc:>7.3f}")
print("-" * 72)
rate = unparsed / tot if tot else 1.0
print(f"TOTAL rows={tot} unparsed={unparsed} ({100*rate:.2f}%) "
      f"think_rows={think} acc={correct/tot if tot else 0:.4f}")

if samples:
    print("\nunparsed samples:")
    for name, s in samples:
        print(f"  [{name}] {s}")

print("\nfirst 5 raw outputs:")
for line in list(open(task_dirs[0] / "predictions.jsonl"))[:5]:
    r = json.loads(line)
    print(f"  gold={r.get('gold_letter')} pred={r.get('model_answer_letter')} "
          f"out={r.get('model_output_full')!r}")

fail = []
if rate >= 0.05:
    fail.append(f"unparsed rate {100*rate:.2f}% >= 5%")
if think:
    fail.append(f"{think} rows carry <think> -- enable_thinking:false did not take")
if tot and correct / tot < 0.26:
    fail.append(f"accuracy {correct/tot:.3f} at or below the 0.25 chance floor")
print("\nGATE: " + ("FAIL -- " + "; ".join(fail) if fail else "PASS"))
sys.exit(1 if fail else 0)
