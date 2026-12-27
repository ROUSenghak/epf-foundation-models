"""Machine-readable log of every experiment: results/experiments.jsonl, one line per run. Lines are only ever appended."""
import hashlib
import json
import subprocess
from datetime import datetime, timezone

from .paths import HERE, PRICE_CSV, RESULTS, SEED

FILE = RESULTS / "experiments.jsonl"


def log(exp_id: str, question: str, hypothesis: str, **info) -> None:
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "."], cwd=HERE, capture_output=True, text=True).stdout.strip())
    row = {"id": exp_id, "time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "question": question, "hypothesis": hypothesis,
           "code": git + ("+changes" if dirty else ""), "data": hashlib.sha256(PRICE_CSV.read_bytes()).hexdigest()[:12],
           "seed": SEED, "forecast_origin": "D-1, before the auction (12:00)", "status": "done", **info}
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(FILE, "a") as f:
        f.write(json.dumps(row, default=str) + "\n")
