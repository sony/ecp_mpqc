from __future__ import annotations

import datetime
import json
import re
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
CLEAN_ROOT = ROOT / "data"
TABLE_EVAL_CUTOFF = "2026-01-01"
TABLE_EVAL_TS = 1767225600  # 2026-01-01 00:00:00 UTC
PRE_CUTOFF_DATE = "2023-12-01"
PRE_CUTOFF_TS = 1701388800  # 2023-12-01 00:00:00 UTC

USER_TASKS = ["user_demo_pred_mc", "user_preference_pred_mc", "population_response_pred_mc"]

TASKS: dict[str, list[str]] = {
    "movie": [
        "budget_inference_mc", "commercial_outcome_mc", "franchise_detection_mc",
        "international_share_mc", "opening_weekend_band_mc", "release_pattern_mc",
        "release_scale_tier_mc", "second_weekend_dropoff_mc", "studio_match_mc",
        "tagline_match_mc",
        *USER_TASKS,
    ],
    "game": [
        "audience_mc", "creator_style_mc", "genre_mc",
        "keyword_prediction_mc", "polarization_mc", "profitability_mc",
        "release_season_mc", "review_sentiment_mc", "studio_match_mc", "tagline_match_mc",
        *USER_TASKS,
    ],
    "music": [
        "artist_id_mc", "genre_mc", "popularity_mc", "season_mc",
        *USER_TASKS,
    ],
}

NO_CUTOFF_TASKS: set[tuple[str, str]] = {
    (dom, task) for dom in ("movie", "game", "music") for task in USER_TASKS
}

# All tasks use 4-choice MC (A/B/C/D); chance = 0.25
CHANCE = 0.25

CLOSED_SET_TASKS: set[tuple[str, str]] = {
    ("movie", "budget_inference_mc"),
    ("movie", "commercial_outcome_mc"),
    ("movie", "international_share_mc"),
    ("movie", "opening_weekend_band_mc"),
    ("movie", "release_pattern_mc"),
    ("movie", "release_scale_tier_mc"),
    ("movie", "second_weekend_dropoff_mc"),
    ("game", "audience_mc"),
    ("game", "genre_mc"),
    ("game", "polarization_mc"),
    ("game", "release_season_mc"),
    ("game", "review_sentiment_mc"),
    ("music", "genre_mc"),
    ("music", "popularity_mc"),
    ("music", "season_mc"),
    ("movie", "user_demo_pred_mc"),
    ("game", "user_demo_pred_mc"),
    ("music", "user_demo_pred_mc"),
}


def is_closed_set(domain: str, task: str) -> bool:
    return (domain, task) in CLOSED_SET_TASKS

EXAMPLE_ROW_CID: dict[tuple[str, str], int] = {
    ("movie", "budget_inference_mc"):       21624,
    ("movie", "commercial_outcome_mc"):     21624,
    ("movie", "international_share_mc"):    21624,
    ("movie", "opening_weekend_band_mc"):   21624,
    ("movie", "release_pattern_mc"):        21624,
    ("movie", "release_scale_tier_mc"):     21624,
    ("movie", "second_weekend_dropoff_mc"): 21624,
    ("movie", "studio_match_mc"):           21704,
    ("movie", "franchise_detection_mc"):    22617,
    ("movie", "tagline_match_mc"):          23635,
    ("game",  "audience_mc"):            7987,
    ("game",  "genre_mc"):               7987,
    ("game",  "tagline_match_mc"):       7603,
    ("game",  "keyword_prediction_mc"):  7987,
    ("game",  "creator_style_mc"):       7987,
    ("game",  "studio_match_mc"):        7987,
    ("game",  "release_season_mc"):      7987,
    ("game",  "polarization_mc"):        7987,
    ("game",  "review_sentiment_mc"):    7987,
    ("game",  "profitability_mc"):      25655,
    ("music", "genre_mc"):             301404,
    ("music", "popularity_mc"):        301404,
    ("music", "season_mc"):            301404,
    ("music", "artist_id_mc"):         303111,
}


def example_row(domain: str, task: str, path) -> dict:
    want = EXAMPLE_ROW_CID.get((domain, task))
    if want is not None and not is_no_cutoff_task(domain, task) \
            and not is_post_cutoff(domain, want):
        print(f"WARNING: {domain}/{task} pins content_id {want}, which is not post-cutoff")
    first = None
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if first is None:
                first = row
            if want is not None and row.get("content_id") == want:
                return row
    if want is not None:
        print(f"WARNING: {domain}/{task} has no content_id {want}; using the first row")
    return first


def is_no_cutoff_task(domain: str, task: str) -> bool:
    return (domain, task) in NO_CUTOFF_TASKS


MIN_POST_ROWS = 30


def is_ne_post(domain: str, task: str) -> bool:
    if is_no_cutoff_task(domain, task):
        return False  
    return len(select_post_cutoff_rows(domain, task)) < MIN_POST_ROWS


# ─── Path helpers ─────────────────────────────────────────────────────────────

def task_dir(domain: str, task: str) -> Path:
    if is_no_cutoff_task(domain, task):
        return CLEAN_ROOT / domain / "task" / task  # no text_only/ subdir
    return CLEAN_ROOT / domain / "task" / task / "text_only"


def text_file(domain: str, cid) -> Path:
    return CLEAN_ROOT / domain / "text" / f"{cid}.jsonl"


# ─── Post-cutoff lookup tables (built once per process) ───────────────────────

_movie_dates: dict[int, str] = {}      # cid -> ISO date string
_game_ts: dict[int, int] = {}          # cid -> unix timestamp
_music_years: dict[int, int] = {}      # cid -> true release year
_music_charts_cids: set[int] = set()   # cid -> appeared on a 2026 chart (NOT "released in 2026")
_movie_dates_loaded = False
_game_ts_loaded = False
_music_cids_loaded = False


def _load_movie_dates() -> None:
    global _movie_dates_loaded
    if _movie_dates_loaded:
        return
    text_dir = CLEAN_ROOT / "movie" / "text"
    for f in text_dir.glob("*.jsonl"):
        try:
            rec = json.loads(f.read_text())
            d = rec.get("release_date") or ""
            if d:
                _movie_dates[int(f.stem)] = d[:10]
        except Exception:
            pass
    _movie_dates_loaded = True


def _load_game_ts() -> None:
    global _game_ts_loaded
    if _game_ts_loaded:
        return
    text_dir = CLEAN_ROOT / "game" / "text"
    for f in text_dir.glob("*.jsonl"):
        try:
            rec = json.loads(f.read_text())
            ts = rec.get("first_release_timestamp")
            if ts is not None:
                _game_ts[int(f.stem)] = int(ts)
        except Exception:
            pass
    _game_ts_loaded = True


def _load_music_years() -> None:
    global _music_cids_loaded
    if _music_cids_loaded:
        return
    path = CLEAN_ROOT / "music" / "release_year.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Run: uv run python scripts/build_music_year_map.py"
        )
    blob = json.loads(path.read_text())
    _music_years.update({int(k): int(v) for k, v in blob["year"].items()})
    _music_charts_cids.update(int(c) for c in blob["charts_2026"])
    _music_cids_loaded = True


def _as_cid(cid) -> Optional[int]:
    if isinstance(cid, (list, tuple)) or cid in (None, ""):
        return None
    try:
        return int(cid)
    except (TypeError, ValueError):
        return None


def is_post_cutoff(domain: str, cid) -> bool:
    """Return True if the content was RELEASED on/after 2026-01-01."""
    cid = _as_cid(cid)
    if cid is None:
        return False
    if domain == "movie":
        _load_movie_dates()
        d = _movie_dates.get(cid, "")
        return bool(d) and d >= TABLE_EVAL_CUTOFF
    elif domain == "game":
        _load_game_ts()
        ts = _game_ts.get(cid)
        return ts is not None and ts >= TABLE_EVAL_TS
    elif domain == "music":
        _load_music_years()
        if cid not in _music_charts_cids:
            return False
        y = _music_years.get(cid)
        return y is not None and y >= 2026
    return False


def is_pre_cutoff(domain: str, cid) -> bool:
    cid = _as_cid(cid)
    if cid is None:
        return False
    if domain == "movie":
        _load_movie_dates()
        d = _movie_dates.get(cid, "")
        return bool(d) and d < TABLE_EVAL_CUTOFF
    elif domain == "game":
        _load_game_ts()
        ts = _game_ts.get(cid)
        return ts is not None and ts < TABLE_EVAL_TS
    elif domain == "music":
        _load_music_years()
        if cid not in _music_charts_cids:
            return True  # every non-chart music source tops out well before 2026
        y = _music_years.get(cid)
        return y is not None and y < 2026
    return False


def is_pre_eval_cutoff(domain: str, cid) -> bool:
    cid = _as_cid(cid)
    if cid is None:
        return False
    if domain == "movie":
        _load_movie_dates()
        d = _movie_dates.get(cid, "")
        return bool(d) and d < PRE_CUTOFF_DATE
    elif domain == "game":
        _load_game_ts()
        ts = _game_ts.get(cid)
        return ts is not None and ts < PRE_CUTOFF_TS
    elif domain == "music":
        _load_music_years()
        if cid not in _music_charts_cids:
            return True  
        y = _music_years.get(cid)
        return y is not None and y < 2023
    return False


def release_label(domain: str, task: str, cid) -> str:
    if is_no_cutoff_task(domain, task):
        return "no release date"
    key = _as_cid(cid)
    stamp = ""
    if key is not None:
        if domain == "movie":
            _load_movie_dates()
            stamp = _movie_dates.get(key, "")[:7]
        elif domain == "game":
            _load_game_ts()
            ts = _game_ts.get(key)
            if ts is not None:
                stamp = datetime.datetime.fromtimestamp(
                    ts, datetime.timezone.utc).strftime("%Y-%m")
        elif domain == "music":
            _load_music_years()
            y = _music_years.get(key)
            stamp = str(y) if y is not None else ""
    if not stamp:
        return "undated"
    side = "post-cutoff" if is_post_cutoff(domain, key) else "pre-cutoff"
    return f"{side}, {stamp}"


# ─── Row I/O ──────────────────────────────────────────────────────────────────

def read_jsonl(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def normalize_no_cutoff_row(row: dict) -> dict:
    if "content_id" in row and "label" in row:
        return row
    msgs = row.get("messages", [])
    gold = (msgs[-1]["content"].strip().strip('"\'').upper()
            if msgs and msgs[-1]["role"] == "assistant" else "")
    row = dict(row)
    row.setdefault("content_id", row.get("item_id", ""))
    row.setdefault("label", gold)
    return row


def select_post_cutoff_rows(domain: str, task: str) -> list[dict]:
    rows = read_jsonl(task_dir(domain, task) / "test.jsonl")
    if is_no_cutoff_task(domain, task):
        return [normalize_no_cutoff_row(r) for r in rows]
    return [r for r in rows if is_post_cutoff(domain, r.get("content_id", ""))]


def select_pre_cutoff_rows(domain: str, task: str) -> list[dict]:
    if is_no_cutoff_task(domain, task):
        return []
    rows = read_jsonl(task_dir(domain, task) / "test.jsonl")
    return [r for r in rows if is_pre_cutoff(domain, r.get("content_id", ""))]


def select_eval_rows(domain: str, task: str, slice_: str = "post",
                     cap: int = 0, seed: int = 13) -> list[dict]:
    
    if slice_ == "post":
        rows = select_post_cutoff_rows(domain, task)
    elif slice_ == "pre":
        rows = select_pre_cutoff_rows(domain, task)
    elif slice_ == "all":
        rows = read_jsonl(task_dir(domain, task) / "test.jsonl")
        if is_no_cutoff_task(domain, task):
            rows = [normalize_no_cutoff_row(r) for r in rows]
    else:
        raise ValueError(f"unknown slice {slice_!r}")
    if cap and len(rows) > cap:
        import random
        rows = sorted(rows, key=lambda r: str(r.get("content_id", "")))
        random.Random(seed).shuffle(rows)
        rows = rows[:cap]
    return _assign_eval_uids(rows)


def _assign_eval_uids(rows: list[dict]) -> list[dict]:
    seen: dict[str, int] = {}
    for r in rows:
        cid = str(r.get("content_id"))
        k = seen.get(cid, 0)
        seen[cid] = k + 1
        r["_eval_uid"] = cid if k == 0 else f"{cid}#{k}"
    return rows


def eval_uid(row: dict) -> str:
    return str(row.get("_eval_uid") or row.get("eval_uid") or row.get("content_id"))



SKILL_FAMILY: dict[str, list[tuple[str, str]]] = {
    "content_understanding": [
        ("movie", "franchise_detection_mc"), ("movie", "tagline_match_mc"),
        ("game", "genre_mc"), ("game", "keyword_prediction_mc"), ("game", "audience_mc"),
        ("game", "tagline_match_mc"),
        ("music", "genre_mc"),
    ],
    "creator_recognition": [
        ("movie", "studio_match_mc"),
        ("game", "studio_match_mc"), ("game", "creator_style_mc"),
        ("music", "artist_id_mc"),
    ],
    "release_strategy": [
        ("movie", "release_pattern_mc"), ("movie", "release_scale_tier_mc"),
        ("game", "release_season_mc"),
        ("music", "season_mc"),
    ],
    "market_prediction": [
        ("movie", "budget_inference_mc"), ("movie", "commercial_outcome_mc"),
        ("movie", "international_share_mc"), ("movie", "opening_weekend_band_mc"),
        ("movie", "second_weekend_dropoff_mc"),
        ("game", "profitability_mc"), ("game", "polarization_mc"),
        ("game", "review_sentiment_mc"),
        ("music", "popularity_mc"),
    ],
    "user_modeling": [
        (d, t) for d in ("movie", "game", "music") for t in USER_TASKS
    ],
}

FAMILY_LABEL = {
    "content_understanding": "Content Understanding",
    "creator_recognition": "Creator Recognition",
    "release_strategy": "Release Strategy",
    "market_prediction": "Market Prediction",
    "user_modeling": "User Modeling",
}
HELDOUT_TASKS: set[tuple[str, str]] = {
    ("game", "keyword_prediction_mc"),       # content_understanding
    ("game", "studio_match_mc"),             # creator_recognition
    ("movie", "release_scale_tier_mc"),      # release_strategy
    ("movie", "second_weekend_dropoff_mc"),  # market_prediction
    ("music", "user_demo_pred_mc"),          # user_modeling
}

TRAIN_ONLY_TASKS: set[tuple[str, str]] = set()


def is_heldout(domain: str, task: str) -> bool:
    return (domain, task) in HELDOUT_TASKS


def is_scored(domain: str, task: str) -> bool:
    return (domain, task) not in TRAIN_ONLY_TASKS


def family_of(domain: str, task: str) -> str | None:
    for fam, pairs in SKILL_FAMILY.items():
        if (domain, task) in pairs:
            return fam
    return None


def _check_family_map() -> None:
    registered = {(d, t) for d in TASKS for t in TASKS[d]}
    mapped = {p for ps in SKILL_FAMILY.values() for p in ps}
    if mapped != registered:
        raise AssertionError(
            "SKILL_FAMILY out of sync with TASKS\n"
            f"  missing from map: {sorted(registered - mapped)}\n"
            f"  not in TASKS    : {sorted(mapped - registered)}"
        )
    for fam, pairs in SKILL_FAMILY.items():
        for dom in ("movie", "game", "music"):
            cell = [p for p in pairs if p[0] == dom]
            if cell and all(p in HELDOUT_TASKS for p in cell):
                raise AssertionError(
                    f"({dom}, {fam}) has no in-distribution task left after held-out removal"
                )


_check_family_map()


# ─── Answer parsing ───────────────────────────────────────────────────────────

_LETTER_RE = re.compile(r'\b([A-D])\b')
_THINK_RE = re.compile(r'<think>.*?</think>', re.DOTALL)
_OPTION_RE = re.compile(r'^\s*(?:\(([A-D])\)|([A-D])[.)]) {1,3}(.+?)\s*$')


def parse_options(messages: list[dict]) -> dict[str, str]:
    user_text = ""
    for m in messages:
        if m.get("role") == "user":
            user_text = m.get("content", "")  # take the last user turn
    opts: dict[str, str] = {}
    for line in user_text.splitlines():
        mm = _OPTION_RE.match(line)
        if mm:
            letter = (mm.group(1) or mm.group(2)).upper()
            opts[letter] = mm.group(3).strip()
    return opts


def parse_answer(text: str) -> Optional[str]:
    if not text:
        return None
    # Strip thinking block first
    stripped = _THINK_RE.sub("", text).strip()
    if not stripped:
        stripped = text
    # Try JSON {"answer": "X"}
    m = re.search(r'"answer"\s*:\s*"([A-D])"', stripped, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    # Find the last A-D letter
    letters = _LETTER_RE.findall(stripped.upper())
    if letters:
        return letters[-1]
    return None


# ─── Scoring ──────────────────────────────────────────────────────────────────

def normalize(raw: float, chance: float = CHANCE) -> float:
    return (raw - chance) / (1.0 - chance)


def _clean_letter(x) -> str:
    return str(x or "").strip().strip('"\'').upper()


def score_predictions(preds: list[dict]) -> dict:
    if not preds:
        return {"n": 0, "raw": None, "norm": None}
    correct = 0
    for p in preds:
        g = _clean_letter(p.get("gold_letter"))
        a = _clean_letter(p.get("model_answer_letter"))
        if g and a:
            correct += int(g == a)
        else:
            correct += int(p.get("score", 0) == 1)
    n = len(preds)
    raw = correct / n
    return {"n": n, "correct": correct, "raw": raw, "norm": normalize(raw)}


def macro_f1_over_values(preds: list[dict]) -> Optional[float]:
    rows = [(p.get("gold_value"), p.get("pred_value", "")) for p in preds]
    rows = [(g, pr) for g, pr in rows if g not in (None, "")]
    if not rows:
        return None
    classes = sorted({g for g, _ in rows})
    f1s = []
    for c in classes:
        tp = sum(1 for g, pr in rows if g == c and pr == c)
        fp = sum(1 for g, pr in rows if g != c and pr == c)
        fn = sum(1 for g, pr in rows if g == c and pr != c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return sum(f1s) / len(f1s) if f1s else None


def score_predictions_full(preds: list[dict], domain: str, task: str) -> dict:
    """Accuracy (raw/norm) for any task, plus value-based macro-F1 on closed-set
    tasks only (None elsewhere)."""
    sc = score_predictions(preds)
    sc["macro_f1"] = macro_f1_over_values(preds) if is_closed_set(domain, task) else None
    return sc


# ─── Predictions writer ───────────────────────────────────────────────────────

def write_predictions(out_dir: Path, records: list[dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "predictions.jsonl"
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def make_pred_record(row: dict, model_output: str, prompt_tokens: int = 0,
                     completion_tokens: int = 0) -> dict:
    gold = str(row.get("label", "")).strip().upper()
    pred = parse_answer(model_output) or ""
    opts = parse_options(row.get("messages", []))
    # Log the exact prompt that was sent, so every run is auditable after the fact.
    sys_txt = usr_txt = ""
    for m in extract_text_messages(row):
        if m["role"] == "system":
            sys_txt = m["content"]
        elif m["role"] == "user":
            usr_txt = m["content"]
    return {
        "content_id": row.get("content_id"),
        "eval_uid": eval_uid(row),
        "task_number": row.get("task_number"),
        "input_system": sys_txt,
        "input_user": usr_txt,
        "model_output_full": model_output,
        "model_answer_letter": pred,
        "gold_letter": gold,
        "gold_value": opts.get(gold, ""),
        "pred_value": opts.get(pred, ""),
        "score": int(pred == gold and bool(gold)),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


# ─── Message extractor (text-only) ────────────────────────────────────────────

def extract_text_messages(row: dict) -> list[dict]:
    """Return [system, user] messages with any stray image/video tokens stripped."""
    msgs = []
    for m in row.get("messages", []):
        if m["role"] == "assistant":
            continue  # never send assistant turn to the model
        content = m["content"]
        # Strip <image>, <video>, <audio> placeholder tokens
        content = re.sub(r'<(image|video|audio)>', '', content).strip()
        if content:
            msgs.append({"role": m["role"], "content": content})
    return msgs
