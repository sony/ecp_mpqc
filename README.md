# ECP-Bench

[![arXiv](https://img.shields.io/badge/arXiv-2609.22150-b31b1b.svg)](https://arxiv.org/abs/2609.22150)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

Official implementation of **ECP-Bench**, from the paper *ECP-Bench: Benchmarking and Learning Entertainment Content Promotion with Foundation Models* by Hyomin Kim\*, Bowen Chen\*, Jin Huang\*, Zhao Wang†, Qiaozhu Mei, and Shingo Takamatsu (\* equal contribution, † corresponding author).

This work was conducted as part of a joint research program between **Sony Group Corporation** and the **University of Michigan**.

ECP-Bench evaluates whether foundation models can support content-promotion decisions. It covers three entertainment domains (movies, games, music) and 33 four-choice tasks in five promotion skill families, built from 1.9M collected records. This repo provides the fine-tuning and evaluation code of the paper: building the fine-tuning set, LoRA fine-tuning of Qwen3.5-4B / 9B (ECP-4B / ECP-9B), merging the adapter, and evaluating open-weight models (vLLM), GPT-5.5 (Azure OpenAI) and Gemini 3.1 Pro (batch API) on the post-cutoff test set.

## Quick Start

Reference environment: Python 3.10+ on Linux, one NVIDIA A100-80GB GPU for fine-tuning.

```bash
git clone https://github.com/sony/ecp_mpqc
cd ecp_mpqc

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp config.ini.example config.ini
# edit config.ini and set Azure OpenAI + Gemini API keys (only needed for the proprietary baselines)
```

<details>
<summary>Installation notes</summary>

**Prerequisites**

- Python 3.10 or later
- A CUDA GPU for fine-tuning and for serving open-weight models
- vLLM in a **separate** environment (`pip install vllm`), used only to serve models for evaluation
- Base models already in the local Hugging Face cache (`Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B`); `merge_lora.py` reads the base weights from the cache

**API keys in `config.ini`**

| Service | Used for |
|---------|----------|
| Azure OpenAI (GPT-5.5) | `evaluation/eval_gpt5.py` |
| Google Gemini API (Gemini 3.1 Pro) | `evaluation/eval_gemini_batch.py` |

Fine-tuning and open-weight evaluation need no API key.

**Data**

The benchmark data is not bundled in this repository. The code reads it from `data/` at the repo root:

```
data/
  <domain>/                      # movie | game | music
    text/<content_id>.jsonl      # item metadata, used for the release-date cutoff
    task/<task>/text_only/       # train.jsonl, val.jsonl, test.jsonl
    task/<user task>/            # the three user-modeling tasks have no text_only/ level
```

Each row holds the chat `messages` (system + user prompt with options A–D), the gold `label`, and the `content_id`.

**Notes**

- Do not commit `config.ini`; it is ignored by `.gitignore`.
- Fine-tuning logs to Weights & Biases. Set `WANDB_PROJECT` / `WANDB_ENTITY`, or pass `--wandb-project` / `--wandb-entity`.
- All outputs of one experiment go under a run directory `$RUN` (for example `output/<stamp>`).

</details>

## Recommended Workflow

Set a run directory first; every step reads from and writes to it.

```bash
export RUN=output/ecp_run
```

### 1. Build fine-tuning data

```bash
python finetuning/build_ft_data.py --run-dir $RUN
```

Collects the train split of every task that is not held out, and writes `$RUN/others/clean_ft_data/`.

### 2. Fine-tune (LoRA, via ms-swift)

```bash
CUDA_VISIBLE_DEVICES=0 python finetuning/train_qwen35.py \
    --run-dir $RUN --model-id Qwen/Qwen3.5-9B --run-name qwen35_9b_ord \
    --sampling ordinary --epochs 1
```

Use `--model-id Qwen/Qwen3.5-4B` for ECP-4B. Add `--dry-run` for a 10-step smoke test.

### 3. Merge the LoRA adapter into the base weights

```bash
python finetuning/merge_lora.py \
    --adapter $RUN/checkpoint/qwen35_9b_ord/best_checkpoints/best_overall \
    --out $RUN/checkpoint/qwen35_9b_ord/merged_best_overall \
    --base-model-id Qwen/Qwen3.5-9B
```

### 4. Serve and evaluate

Serve each model with vLLM (in the separate vLLM environment), one server per GPU, then point the evaluation client at it:

```bash
# Fine-tuned (merged) checkpoint
vllm serve $RUN/checkpoint/qwen35_9b_ord/merged_best_overall \
    --served-model-name qwen35_9b_ft_best_overall --port 8101 \
    --max-model-len 8192 --gpu-memory-utilization 0.90 --max-num-seqs 96
python evaluation/eval_open_weight.py --run-dir $RUN \
    --model-tag qwen35_9b_ft_best_overall --port 8101 --workers 32 --slice all

# Zero-shot base model
vllm serve Qwen/Qwen3.5-9B --served-model-name qwen35_9b_base --port 8103 \
    --max-model-len 8192 --gpu-memory-utilization 0.90 --max-num-seqs 96
python evaluation/eval_open_weight.py --run-dir $RUN \
    --model-tag qwen35_9b_base --port 8103 --preset qwen --workers 32 --slice all
```

Proprietary baselines (no local server needed):

```bash
python evaluation/eval_gpt5.py --run-dir $RUN --workers 16
python evaluation/eval_gemini_batch.py --run-dir $RUN --phase all
```

After any evaluation run, check the predictions before trusting them (unparsed answers, leaked reasoning text, per-task accuracy):

```bash
python evaluation/qc_predictions.py $RUN/others/clean_eval/<model_tag>
```

### Where to inspect output

| Artifact | Purpose |
|----------|---------|
| `$RUN/others/clean_ft_data/train.jsonl` | Fine-tuning rows |
| `$RUN/others/clean_ft_data/valid_by_task/<domain>__<task>.jsonl` | Per-task validation rows |
| `$RUN/others/clean_ft_data/build_stats.json` | Row counts per task after sampling |
| `$RUN/checkpoint/<run_name>/checkpoint-<step>/` | LoRA adapter and trainer state |
| `$RUN/checkpoint/<run_name>/best_checkpoints/{best_overall,best_balanced,best_worst}/` | Best adapters by three validation criteria |
| `$RUN/others/clean_eval/<model_tag>/<domain>__<task>/predictions.jsonl` | Per-row model output, parsed answer and score |
| `$RUN/others/clean_eval/<model_tag>/summary.json` | Accuracy and macro-F1 per task |

## Benchmark

Five skill families follow the questions a promotion team asks over the content life cycle. All 33 tasks are four-choice questions with shuffled options.

| Skill family | Movie | Game | Music |
|--------------|-------|------|-------|
| Content Understanding | `franchise_detection`, `tagline_match` | `genre`, `keyword_prediction`, `audience`, `tagline_match` | `genre` |
| Creator Recognition | `studio_match` | `studio_match`, `creator_style` | `artist_id` |
| Release Strategy | `release_pattern`, `release_scale_tier` | `release_season` | `season` |
| Market Prediction | `budget_inference`, `commercial_outcome`, `international_share`, `opening_weekend_band`, `second_weekend_dropoff` | `profitability`, `polarization`, `review_sentiment` | `popularity` |
| User Modeling | `user_demo_pred`, `user_preference_pred`, `population_response_pred` | same three | same three |

Task names in the code carry the suffix `_mc`. The registry is `TASKS` and `SKILL_FAMILY` in `common/clean_eval_common.py`.

| Domain | Records collected | Train | Valid | Test | Post-cutoff test |
|--------|------------------:|------:|------:|-----:|-----------------:|
| Movie | 897,999 | 77,456 | 8,412 | 8,016 | 3,234 |
| Game | 793,214 | 132,812 | 16,578 | 16,173 | 8,983 |
| Music | 198,311 | 131,207 | 16,510 | 16,287 | 854 |
| Total | 1,889,524 | 341,475 | 41,500 | 40,476 | 13,071 |

Train, Valid and Test count multiple-choice instances (423,451 in total). Splits are drawn at the level of content, so no item appears in both training and test.

**Contamination control.** Main results use only test content released on or after **2026-01-01**, which is after the knowledge cutoff of every evaluated model. The user-modeling tasks carry no release date and are always evaluated in full.

**Unseen tasks.** One task per skill family is withheld from fine-tuning (`HELDOUT_TASKS`): game `keyword_prediction`, game `studio_match`, movie `release_scale_tier`, movie `second_weekend_dropoff`, music `user_demo_pred`.

### Main results

Overall accuracy and macro-F1 (%) on the post-cutoff test set, macro-averaged over tasks (paper Table 3).

| Model | Type | Acc | F1 |
|-------|------|----:|---:|
| GPT-5.5 | Frontier | 51.9 | 51.6 |
| Gemini 3.1 Pro | Frontier | 50.9 | 50.2 |
| Llama 3.1-8B | Open-weight | 35.2 | 33.8 |
| Gemma 4-12B | Open-weight | 41.0 | 40.2 |
| Gemma 4-31B | Open-weight | 44.5 | 43.4 |
| Qwen3.5-4B | Open-weight | 37.6 | 35.2 |
| Qwen3.5-9B | Open-weight | 39.2 | 38.2 |
| **ECP-4B (ours)** | Fine-tuned Qwen3.5-4B | **60.3** | **59.6** |
| **ECP-9B (ours)** | Fine-tuned Qwen3.5-9B | 59.5 | 59.2 |

## Configuration

| Knob | Location | Paper default | What it controls |
|------|----------|---------------|------------------|
| `--model-id` | `train_qwen35.py` | `Qwen/Qwen3.5-9B` / `Qwen/Qwen3.5-4B` | Backbone (ECP-9B / ECP-4B) |
| `--epochs` | `train_qwen35.py` | `1` | Cosine learning-rate horizon |
| `--sampling` | `train_qwen35.py` | `ordinary` | `weighted` balances answer values within each task |
| `--per-device-batch`, `--grad-accum` | `train_qwen35.py` | `8`, `2` | Effective batch size 16 |
| `--max-length` | `train_qwen35.py` | `1024` | Maximum sequence length |
| `--budget`, `--tau` | `build_ft_data.py` | `200000`, `2.0` | Size of the fine-tuning set and the per-task sampling temperature |
| `--slice` | `eval_*.py` | `post` | `post` (released on or after 2026-01-01), `pre`, or `all` test rows |
| `--preset` | `eval_open_weight.py` | `qwen` | Decoding settings per model family (`qwen`, `gemma4`, `llama3`, `mistral`) |
| `--domains`, `--tasks` | `eval_*.py` | all | Restrict the evaluation to some domains or tasks |

LoRA settings are fixed in `train_qwen35.py`: r = 16, α = 32, dropout 0.05 on `q_proj`, `k_proj`, `v_proj`, `o_proj`; AdamW, learning rate 1e-4, cosine schedule with 3% warmup, weight decay 0.01, bf16, seed 7.

## Project Structure

```
ecp_mpqc/
  config.ini.example            # copy to config.ini (local only) and fill in API keys
  requirements.txt
  common/
    clean_eval_common.py        # task registry, skill families, cutoff logic, answer parsing, scoring, I/O
    data_distribution_common.py # instance counts per domain and task
  finetuning/
    build_ft_data.py            # build the fine-tuning and per-task validation sets
    train_qwen35.py             # LoRA fine-tuning of Qwen3.5-4B / 9B via ms-swift
    merge_lora.py               # merge the LoRA adapter into the base weights
  evaluation/
    eval_open_weight.py         # open-weight and fine-tuned models through a local vLLM server
    eval_gpt5.py                # GPT-5.5 through Azure OpenAI
    eval_gemini_batch.py        # Gemini 3.1 Pro through the batch API (build / submit / collect)
    qc_predictions.py           # check predictions after an evaluation run
```

## Data Sources

ECP-Bench is built from publicly available research datasets and official APIs: IMDb non-commercial datasets, the MediaWiki API and Amazon Reviews 2023 (movies); the IGDB API, PlayMyData and Open Play (games); MusicBrainz, the AcoustID API and MLHD+ (music). Sources, licences and the redistribution policy are listed in Appendix C of the paper. Raw media and raw text are not redistributed.

## Citation

<details>
<summary>BibTeX and contact</summary>

If you find this repository relevant or useful to your research, please consider citing our paper:

```bibtex
@article{kim2026ecpbench,
      title={ECP-Bench: Benchmarking and Learning Entertainment Content Promotion with Foundation Models},
      author={Hyomin Kim and Bowen Chen and Jin Huang and Zhao Wang and Qiaozhu Mei and Shingo Takamatsu},
      journal={arXiv preprint arXiv:2609.22150},
      year={2026},
      url={https://arxiv.org/abs/2609.22150},
}
```

For questions or issues, please open an issue/PR or reach out to the corresponding author, Zhao Wang (**zhao.wang@sony.com**).

</details>
