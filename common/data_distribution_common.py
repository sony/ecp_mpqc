import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
import clean_eval_common as C  # noqa: E402

DOMAINS = ["movie", "game", "music"]
DOM_LABEL = {"movie": "Movie", "game": "Game", "music": "Music"}


def pretty_task(task: str) -> str:
    name = task.removesuffix("_mc").removesuffix("_pred")
    return name.replace("_", " ").title()


def task_counts(dom: str) -> list[tuple[str, int]]:
    """[(task, row_count), ...] for one domain, sorted largest-first."""
    rows = []
    for task in sorted(C.TASKS[dom]):
        td = C.task_dir(dom, task)
        n = 0
        for sp in ("train", "val", "test"):
            f = td / f"{sp}.jsonl"
            if f.exists():
                n += sum(1 for _ in open(f))
        rows.append((task, n))
    rows.sort(key=lambda x: -x[1])
    return rows


def load_distribution():
    """(per_domain, dom_totals, grand_total) -- the full (domain, task) count tree."""
    per_domain = {dom: task_counts(dom) for dom in DOMAINS}
    dom_totals = {dom: sum(n for _, n in per_domain[dom]) for dom in DOMAINS}
    grand_total = sum(dom_totals.values())
    return per_domain, dom_totals, grand_total
