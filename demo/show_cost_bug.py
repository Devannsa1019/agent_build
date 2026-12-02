"""Video demo: the Phase 2 cost bug, before and after, from the real logs.

Reads the 25-question batch that ran BEFORE the fix (runs/check_20261202-172032.json),
shows what it reported, why, and what the logged tokens really cost.
Run: .\\.venv\\Scripts\\python.exe demo\\show_cost_bug.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "csv_agent"))
from runlog import _price  # noqa: E402

batch = json.loads(Path("runs/check_20261202-172032.json").read_text(encoding="utf-8"))
reported = sum(r["cost_usd"] for r in batch)
tokens = sum(r["tokens"] for r in batch)
print("BEFORE THE FIX (what the logs said)")
print(f"  {len(batch)} questions, {tokens:,} tokens, reported cost ${reported:.4f}\n")

null_calls = Counter()
priced_runs = []
real = 0.0
for r in batch:
    for line in (Path(r["run_dir"]) / "run.jsonl").open(encoding="utf-8"):
        e = json.loads(line)
        if e["event"] != "model_call":
            continue
        if e["cost_usd"] is None:
            null_calls[e["model"]] += 1
        p = _price(e["model"])
        real += sum(e["usage"][k] * p[k] for k in p) / 1e6
    if r["cost_usd"]:
        priced_runs.append(r["cost_usd"])

print("WHY (log evidence)")
for model, n in null_calls.items():
    print(f"  {n} model calls on {model} logged cost_usd = null")
print(f"  the {len(priced_runs)} runs that had a price sum to "
      f"{' + '.join(f'{c:.5f}' for c in priced_runs)} = ${sum(priced_runs):.4f}")
print("  root cause in runlog.py:  self.cost_usd += cost or 0.0   ('no price' became $0)\n")

print("AFTER THE FIX (same logged tokens, priced properly)")
print(f"  real cost ${real:.4f}  ->  the old report was {real / reported:.1f}x too low")
