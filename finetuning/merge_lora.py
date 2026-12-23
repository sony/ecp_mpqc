from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

DEFAULT_BASE_MODEL_ID = "Qwen/Qwen3.5-9B"


def resolve_base_snapshot(model_id: str) -> Path:
    """Local HF cache snapshot dir for model_id (must already be downloaded)."""
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(model_id, local_files_only=True))


def lora_pairs(adapter_dir: Path) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    scaling = cfg["lora_alpha"] / cfg["r"]
    sd = load_file(adapter_dir / "adapter_model.safetensors")
    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for k in sd:
        if ".lora_A" not in k:
            continue
        kb = k.replace(".lora_A", ".lora_B")
        if kb not in sd:
            raise SystemExit(f"lora_A without matching lora_B: {k}")
        # base_model.model.<base weight name minus .weight>.lora_A.weight
        target = k.replace("base_model.model.", "", 1)
        target = target.replace(".lora_A.weight", ".weight")
        target = target.replace(".lora_A.default.weight", ".weight")
        pairs[target] = (sd[k], sd[kb])
    return pairs, scaling


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--base", type=Path, default=None,
                    help="Local base-model snapshot dir. If omitted, resolved from "
                         "the local HF cache for --base-model-id.")
    ap.add_argument("--base-model-id", default=DEFAULT_BASE_MODEL_ID,
                    help="HF model id to resolve --base from when --base is omitted.")
    args = ap.parse_args()
    if args.base is None:
        args.base = resolve_base_snapshot(args.base_model_id)
        print(f"resolved base snapshot for {args.base_model_id}: {args.base}")

    pairs, scaling = lora_pairs(args.adapter)
    print(f"adapter: {len(pairs)} target weights, scaling={scaling}")

    args.out.mkdir(parents=True, exist_ok=True)
    # everything except the weight shards: config, tokenizer, preprocessor, chat template
    for f in sorted(args.base.iterdir()):
        if f.is_file() and not f.name.endswith(".safetensors"):
            shutil.copy(f, args.out / f.name)   # follows the HF blob symlinks
            print(f"  copied {f.name}")

    shards = sorted(args.base.glob("*.safetensors"))
    applied: set[str] = set()
    for shard in shards:
        sd = load_file(shard)
        hits = 0
        for name, (A, B) in pairs.items():
            if name not in sd:
                continue
            W = sd[name]
            delta = (B.to(torch.float32) @ A.to(torch.float32)) * scaling
            if delta.shape != W.shape:
                raise SystemExit(f"shape mismatch {name}: delta {tuple(delta.shape)} vs W {tuple(W.shape)}")
            sd[name] = (W.to(torch.float32) + delta).to(W.dtype)
            applied.add(name)
            hits += 1
        save_file(sd, str(args.out / shard.name), metadata={"format": "pt"})
        print(f"  {shard.name}: merged {hits} weights")

    missed = set(pairs) - applied
    if missed:
        raise SystemExit(f"ERROR: {len(missed)} adapter targets never matched a base weight, "
                         f"e.g. {sorted(missed)[:3]}")
    print(f"OK: merged all {len(applied)} LoRA targets -> {args.out}")


if __name__ == "__main__":
    main()
