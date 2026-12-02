"""Read every run log and summarise what the agent did, so patterns show across runs.

Per run: question, model, status, grade, turns, tool calls, tool errors, repeated queries,
plan revisions, where the time went (model / tools / retry waits) and where the tokens went.
Then totals across runs: failure statuses, the costliest tool outputs, repeats.

Usage:
  python csv_agent/analyze_runs.py                    # all runs
  python csv_agent/analyze_runs.py --since 20261202-1600 --model gemini-4-hydrogen
  python csv_agent/analyze_runs.py --csv runs/summary.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from check import QUESTIONS, grade, load  # noqa: E402
from runlog import _price  # noqa: E402

RUNS = Path("runs")
WAIT_RE = re.compile(r"waiting (\d+)s")
# a query that only re-asks what describe_table already returned: one column's distinct
# values or counts, a row count, min/max or a distinct count, with no filter
PROFILE_LIKE = re.compile(
    r"^select\s+(distinct\s+[\w\"]+|[\w\"]+\s*,\s*count\(\*\)(\s+as\s+\w+)?"
    r"|count\(\*\)(\s+as\s+\w+)?|min\([\w\"]+\)\s*(as\s+\w+)?\s*,\s*max\([\w\"]+\)(\s+as\s+\w+)?"
    r"|count\(distinct\s+[\w\"]+\)(\s+as\s+\w+)?)"
    r"\s+from\s+\w+(\s+group\s+by\s+[\w\"]+)?(\s+order\s+by\s+[^;]+)?$")


_LISTED: dict[str, set[str]] = {}
_COL_RE = re.compile(r"^select\s+(?:distinct\s+|count\(distinct\s+|min\(|count\(\*\).*?)?\"?(\w+)")


def _profile_columns(csv_path: str) -> set[str]:
    """Columns whose every distinct value describe_table lists (the low-cardinality ones)."""
    if csv_path not in _LISTED:
        from tools import CsvDatabase
        try:
            prof = CsvDatabase(csv_path).describe_table()
            _LISTED[csv_path] = {c["column"].lower() for c in prof["columns"] if "values" in c}
        except OSError:
            _LISTED[csv_path] = set()
    return _LISTED[csv_path]


def _is_profile_reask(query: str, listed: set[str]) -> bool:
    """A filter-free query for facts describe_table already gave: the values or counts of a
    column it lists in full, or a row count / min-max / distinct count (given for every column)."""
    if not PROFILE_LIKE.match(query):
        return False
    if re.match(r"^select\s+(count\(\*\)|min\(|count\(distinct)", query):
        return True
    m = _COL_RE.match(query)
    return bool(m) and m.group(1).lower() in listed


def _cost(calls: list[dict]) -> float | None:
    total = 0.0
    for c in calls:
        price = _price(c["model"])
        if price is None:
            return None
        total += sum(c["usage"][k] * price[k] for k in price) / 1e6
    return total


def read_run(run_dir: Path) -> dict | None:
    path = run_dir / "run.jsonl"
    if not path.exists():
        return None
    events = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    start = next((e for e in events if e["event"] == "run_start"), None)
    if not start:
        return None
    end = next((e for e in events if e["event"] == "run_end"), None)
    calls = [e for e in events if e["event"] == "model_call"]
    # tool calls the MODEL made; the harness's preloaded describe_table is counted apart
    all_tools = [e for e in events if e["event"] == "tool_call"]
    tools = [t for t in all_tools if "harness" not in str(t["input"].get("called_by", ""))]
    notes = [e["message"] for e in events if e["event"] == "harness_note"]
    queries = [re.sub(r"\s+", " ", t["input"].get("query", "")).strip().rstrip(";").lower()
               for t in tools if t["name"] == "run_sql"]
    out_chars = Counter()
    for t in all_tools:
        out_chars[t["name"]] += len(json.dumps(t["output"], default=str))
    return {
        "run": run_dir.name,
        "question": start["question"],
        "model": start["config"].get("model"),
        "preload": bool(start["config"].get("preload_profile", False)),
        "profile_reasks": sum(_is_profile_reask(q, _profile_columns(start.get("csv", "")))
                              for q in queries),
        "run_sql": len(queries),
        # recomputed from logged tokens at today's prices, so logs written before the
        # unpriced-model fix (which recorded $0) are costed correctly too
        "cost": _cost(calls),
        "cache_read": sum(c["usage"]["cache_read"] for c in calls),
        "status": end["status"] if end else "no_run_end",
        "end": end,
        "turns": len(calls),
        "tool_calls": len(tools),
        "tool_errors": sum(t["is_error"] for t in tools),
        "error_msgs": [str(t["output"])[:90] for t in tools if t["is_error"]],
        "tools_by_name": Counter(t["name"] for t in tools),
        "repeated_queries": sum(n - 1 for n in Counter(queries).values() if n > 1),
        "describe_calls": sum(t["name"] == "describe_table" for t in tools),
        "plan_revisions": sum(e["event"] == "plan" for e in events),
        "model_s": sum(c["duration_s"] for c in calls),
        "tool_s": sum(t["duration_s"] for t in tools),
        "wait_s": sum(int(m.group(1)) for n in notes for m in [WAIT_RE.search(n)] if m),
        "wall_s": end["wall_time_s"] if end else None,
        "in_tokens_by_turn": [c["usage"]["input"] + c["usage"]["cache_read"] for c in calls],
        "out_tokens": sum(c["usage"]["output"] for c in calls),
        "tool_out_chars": out_chars,
        "nudged": any("reminding" in n for n in notes),
        "final": (end or {}).get("final"),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--since", help="only runs whose folder name sorts at or after this stamp")
    p.add_argument("--model")
    p.add_argument("--csv", help="also write the per-run table to this CSV file")
    a = p.parse_args()

    df = load()
    by_text = {q: (qid, kind, fn) for qid, (q, fn, kind) in QUESTIONS.items()}
    runs = []
    for d in sorted(RUNS.iterdir()):
        if not d.is_dir() or (a.since and d.name < a.since):
            continue
        r = read_run(d)
        if not r or (a.model and r["model"] != a.model):
            continue
        qid, kind, fn = by_text.get(r["question"], (None, None, None))
        r["qid"] = qid or "-"
        if qid and r["end"]:
            ok, why = grade(kind, fn(df), {"final": r["final"], "status": r["status"]})
            r["grade"], r["why"] = ("PASS" if ok else "FAIL"), why
        else:
            r["grade"], r["why"] = "-", ""
        runs.append(r)

    if not runs:
        sys.exit("no runs matched")

    print(f"{'run':<17} {'q':<4} {'status':<16} {'grade':<5} {'turns':>5} {'tools':>5} "
          f"{'err':>3} {'rep':>3} {'desc':>4} {'plan':>4} {'model s':>7} {'wait s':>6} "
          f"{'in tok/turn':<26} why")
    for r in runs:
        print(f"{r['run'][:17]:<17} {r['qid']:<4} {r['status']:<16} {r['grade']:<5} "
              f"{r['turns']:>5} {r['tool_calls']:>5} {r['tool_errors']:>3} "
              f"{r['repeated_queries']:>3} {r['describe_calls']:>4} {r['plan_revisions']:>4} "
              f"{r['model_s']:>7.1f} {r['wait_s']:>6} "
              f"{','.join(map(str, r['in_tokens_by_turn']))[:26]:<26} {r['why'][:70]}")

    done = [r for r in runs if r["turns"] > 0]
    print(f"\n{len(runs)} runs, {len(done)} reached the model")
    print("statuses:", dict(Counter(r["status"] for r in runs)))
    graded = [r for r in runs if r["grade"] != "-"]
    if graded:
        print(f"graded: {sum(r['grade'] == 'PASS' for r in graded)}/{len(graded)} pass")
    if done:
        tot_in = sum(sum(r["in_tokens_by_turn"]) for r in done)
        tot_out = sum(r["out_tokens"] for r in done)
        chars = Counter()
        for r in done:
            chars.update(r["tool_out_chars"])
        print(f"tokens: {tot_in} input, {tot_out} output over {sum(r['turns'] for r in done)} turns")
        print("tool output size (chars, all runs):",
              dict(sorted(chars.items(), key=lambda kv: -kv[1])))
        print("tool calls:", dict(sum((r["tools_by_name"] for r in done), Counter())))
        print("tool errors:", sum(r["tool_errors"] for r in done),
              "| repeated identical queries:", sum(r["repeated_queries"] for r in done),
              "| runs with describe_table > 1:", sum(r["describe_calls"] > 1 for r in done),
              "| runs nudged:", sum(r["nudged"] for r in done))
        print(f"time: model {sum(r['model_s'] for r in done):.0f}s, "
              f"tools {sum(r['tool_s'] for r in done):.1f}s, "
              f"retry waits {sum(r['wait_s'] for r in runs)}s")
        errs = Counter(m for r in done for m in r["error_msgs"])
        if errs:
            print("tool error messages:")
            for m, n in errs.most_common(10):
                print(f"  {n}x {m}")

    # side by side per model and preload setting: the before/after view for a change
    groups: dict[tuple, list] = {}
    for r in done:
        groups.setdefault((r["model"], "preload" if r["preload"] else "no preload"), []).append(r)
    if groups:
        print(f"\n{'model':<22} {'setting':<11} {'runs':>4} {'pass':>4} {'turns/run':>9} "
              f"{'sql/run':>7} {'re-ask':>6} {'in tok/run':>10} {'cache rd':>8} {'s/run':>6} "
              f"{'$/run':>8}")
        for (m, s), rs in sorted(groups.items()):
            n = len(rs)
            costs = [r["cost"] for r in rs if r["cost"] is not None]
            cost = f"{sum(costs) / len(costs):.5f}" if len(costs) == n else "unknown"
            print(f"{m:<22} {s:<11} {n:>4} {sum(r['grade'] == 'PASS' for r in rs):>4} "
                  f"{sum(r['turns'] for r in rs) / n:>9.1f} {sum(r['run_sql'] for r in rs) / n:>7.1f} "
                  f"{sum(r['profile_reasks'] for r in rs):>6} "
                  f"{sum(sum(r['in_tokens_by_turn']) for r in rs) / n:>10.0f} "
                  f"{sum(r['cache_read'] for r in rs):>8} {sum(r['model_s'] for r in rs) / n:>6.1f} "
                  f"{cost:>8}")

    if a.csv:
        cols = ["run", "qid", "model", "status", "grade", "why", "turns", "tool_calls",
                "tool_errors", "repeated_queries", "describe_calls", "plan_revisions",
                "model_s", "wait_s", "wall_s", "out_tokens"]
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(cols + ["in_tokens_by_turn"])
            for r in runs:
                w.writerow([r[c] for c in cols] + [" ".join(map(str, r["in_tokens_by_turn"]))])
        print(f"wrote {a.csv}")


if __name__ == "__main__":
    main()
