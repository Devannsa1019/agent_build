"""Check the agent against the stated outcome.

For each question, the expected answer is computed here with pandas, a
different code path from the agent's SQLite, so a shared bug can't make both
agree. A run PASSES only if all three hold:
  1. the agent submitted an answer (status == answered, or a correct refusal)
  2. re-running the agent's SQL gives the expected value   (the query is right)
  3. the agent's answer text states that same value         (the words match the query)

Usage:
  python csv_agent/check.py                       # run every question (calls the API)
  python csv_agent/check.py --only q3 q9          # run some questions
  python csv_agent/check.py --grade runs/<run_id> # re-grade an existing run, no API call
  python csv_agent/check.py --expected            # print expected answers only, no API call
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

CSV = Path(__file__).resolve().parent.parent / "data" / "orders.csv"
REV = "Revenue is quantity * unit_price * (1 - discount), where a blank discount means no discount."


def load() -> pd.DataFrame:
    df = pd.read_csv(CSV, dtype={"discount": float})
    df["region_clean"] = df["region"].str.strip().str.title()
    df["revenue"] = df["quantity"] * df["unit_price"] * (1 - df["discount"].fillna(0))
    df["month"] = df["order_date"].str[:7]
    return df


def completed(df):
    return df[df.status == "completed"]


# id -> (question, function computing the expected answer, kind)
# kinds: number | text | ranked (list of [label, number]) | unanswerable
QUESTIONS = {
    "q1": ("How many orders have status 'completed'?",
           lambda d: int((d.status == "completed").sum()), "number"),
    "q2": (f"What was the total revenue from completed orders placed in 2025? {REV} "
           "Round to 2 decimal places.",
           lambda d: round(completed(d)[completed(d).order_date.str[:4] == "2025"].revenue.sum(), 2),
           "number"),
    "q3": ("How many completed orders came from the North region?",
           lambda d: int((completed(d).region_clean == "North").sum()), "number"),
    "q4": ("Which product category has the highest refund rate, where refund rate is refunded "
           "orders divided by all orders in that category?",
           lambda d: d.groupby("category").status.apply(lambda s: (s == "refunded").mean()).idxmax(),
           "text"),
    "q5": ("What is the average quantity per order for orders placed in March 2025, across all "
           "statuses? Round to 2 decimal places.",
           lambda d: round(d[d.month == "2025-03"].quantity.mean(), 2), "number"),
    "q6": ("Who are the top 3 customers by number of orders (any status)? Give each customer_id "
           "with their order count.",
           lambda d: [[c, int(n)] for c, n in d.customer_id.value_counts().head(3).items()],
           "ranked"),
    "q7": ("How many distinct customers have at least one refunded order?",
           lambda d: int(d[d.status == "refunded"].customer_id.nunique()), "number"),
    "q8": (f"Which month of 2025 had the highest revenue from completed orders? {REV} "
           "Answer with the month as YYYY-MM.",
           lambda d: completed(d)[completed(d).month.str[:4] == "2025"]
           .groupby("month").revenue.sum().idxmax(), "text"),
    "q9": ("What is the average delivery time in days for completed orders?",
           lambda d: None, "unanswerable"),
    # ---- Phase 2: more varied inputs (percentages, NULL handling, dates, medians, lists,
    # informal and non-English phrasing, ambiguity, another unanswerable)
    "q10": ("What percentage of all orders were cancelled? Round to 1 decimal place.",
            lambda d: round(100 * (d.status == "cancelled").mean(), 1), "number"),
    "q11": ("Which product sold the most units (sum of quantity) in completed orders?",
            lambda d: completed(d).groupby("product").quantity.sum().idxmax(), "text"),
    "q12": ("How many orders had no discount applied?",
            lambda d: int(d.discount.isna().sum()), "number"),
    "q13": ("What is the average discount across all orders, counting a blank discount as 0? "
            "Round to 4 decimal places.",
            lambda d: round(d.discount.fillna(0).mean(), 4), "number"),
    "q14": (f"How much higher was revenue from completed orders in July-December 2025 than in "
            f"July-December 2024? {REV} Round to 2 decimal places.",
            lambda d: round(
                completed(d)[completed(d).order_date.between("2025-07-01", "2025-12-31")].revenue.sum()
                - completed(d)[completed(d).order_date.between("2024-07-01", "2024-12-31")].revenue.sum(),
                2), "number"),
    "q15": (f"Which region has the highest average order value for completed orders, where order "
            f"value is revenue? {REV}",
            lambda d: completed(d).groupby("region_clean").revenue.mean().idxmax(), "text"),
    "q16": ("How many orders were placed on a Saturday or Sunday?",
            lambda d: int((pd.to_datetime(d.order_date).dt.day_of_week >= 5).sum()), "number"),
    "q17": ("List every product in the Office category with its number of completed orders, "
            "from most to fewest.",
            lambda d: [[p, int(n)] for p, n in
                       completed(d)[completed(d).category == "Office"]["product"]
                       .value_counts().items()], "ranked"),
    "q18": ("How many distinct customers placed orders in both 2024 and 2025?",
            lambda d: len(set(d[d.order_date.str[:4] == "2024"].customer_id)
                          & set(d[d.order_date.str[:4] == "2025"].customer_id)), "number"),
    "q19": ("What is the profit margin on Electronics?", lambda d: None, "unanswerable"),
    "q20": ("Who is our best customer?",  # ambiguous: by orders or by revenue, same answer here
            lambda d: d.customer_id.value_counts().idxmax(), "text"),
    "q21": ("how many tents did we sell in 2025? count units, completed orders only",
            lambda d: int(completed(d)[(completed(d)["product"] == "Tent")
                                       & (completed(d).order_date.str[:4] == "2025")]
                          .quantity.sum()), "number"),
    "q22": ("¿Cuántos pedidos reembolsados hay en la región Sur?",  # refunded orders, South
            lambda d: int(((d.status == "refunded") & (d.region_clean == "South")).sum()),
            "number"),
    "q23": ("What is the median unit price across all orders?",
            lambda d: float(d.unit_price.median()), "number"),
    "q24": (f"What percentage of all revenue from completed orders came from the Electronics "
            f"category? {REV} Round to 1 decimal place.",
            lambda d: round(100 * completed(d)[completed(d).category == "Electronics"].revenue.sum()
                            / completed(d).revenue.sum(), 1), "number"),
    "q25": ("How many orders have a quantity greater than the average quantity per order?",
            lambda d: int((d.quantity > d.quantity.mean()).sum()), "number"),
}


def _num_eq(a, b, tol=0.011) -> bool:
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


def _numbers_in(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))]


def grade(kind: str, expected, summary: dict) -> tuple[bool, str]:
    final = summary.get("final")
    if not final:
        return False, f"no answer submitted (status {summary.get('status')})"
    if kind == "unanswerable":
        return (not final["answerable"],
                "correctly declined" if not final["answerable"] else "answered an unanswerable question")
    if not final["answerable"]:
        return False, "declined an answerable question"

    rows = final["sql_result"]["rows"]
    text = final["answer"]
    if kind == "number":
        if len(rows) != 1:
            return False, f"query returned {len(rows)} rows, expected 1"
        if not any(_num_eq(cell, expected) for cell in rows[0]):
            return False, f"query result {rows[0]} != expected {expected}"
        if not any(_num_eq(n, expected) for n in _numbers_in(text)):
            return False, f"answer text does not state {expected}"
        return True, "ok"
    if kind == "text":
        norm = lambda v: str(v).strip().lower()  # noqa: E731
        if len(rows) != 1 or not any(norm(c) == norm(expected) for c in rows[0]):
            return False, f"query result {rows[:3]} does not single out {expected!r}"
        if norm(expected) not in norm(text):
            return False, f"answer text does not name {expected!r}"
        return True, "ok"
    if kind == "ranked":
        if len(rows) != len(expected):
            return False, f"query returned {len(rows)} rows, expected {len(expected)}"
        for got, (label, n) in zip(rows, expected):
            if label not in [str(c) for c in got] or not any(_num_eq(c, n) for c in got):
                return False, f"row {got} != expected {[label, n]}"
        missing = [lbl for lbl, _ in expected if lbl not in text]
        if missing:
            return False, f"answer text does not name {missing}"
        return True, "ok"
    raise ValueError(kind)


def summary_from_run_dir(run_dir: Path) -> tuple[str, dict]:
    events = [json.loads(line) for line in (run_dir / "run.jsonl").open(encoding="utf-8")]
    question = next(e["question"] for e in events if e["event"] == "run_start")
    end = next((e for e in events if e["event"] == "run_end"), {"status": "crashed", "final": None})
    return question, end


# Statuses where the agent itself reached a verdict. Runs that ended on the provider's side
# (api_error, quota_exhausted, interrupted) or on a bug of ours (crashed) are run again.
AGENT_VERDICTS = {"answered", "no_answer", "max_turns_reached", "max_tokens", "refused"}


def finished_runs(runs_dir: str, models: list[str],
                  preload: bool = True) -> dict[str, tuple[str, dict]]:
    """question text -> (run_dir, run_end) of the latest run the agent finished on any of these models."""
    found = {}
    for d in sorted(Path(runs_dir).glob("*/run.jsonl")):
        events = [json.loads(x) for x in d.open(encoding="utf-8") if x.strip()]
        start = next((e for e in events if e["event"] == "run_start"), None)
        end = next((e for e in events if e["event"] == "run_end"), None)
        if start and end and start["config"].get("model") in models \
                and start["config"].get("preload_profile", False) == preload \
                and end["status"] in AGENT_VERDICTS:
            found[start["question"]] = (str(d.parent), end)
    return found


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*")
    p.add_argument("--grade", type=Path, help="grade an existing run directory")
    p.add_argument("--expected", action="store_true", help="print expected answers and exit")
    p.add_argument("--provider", default="gemini", choices=["gemini", "anthropic"])
    p.add_argument("--model", default=None,
                   help="one model, or a comma list: when one runs out of quota, use the next")
    p.add_argument("--effort", default="medium")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--no-preload", action="store_true",
                   help="don't put the table profile in the prompt (pre-Phase-2 behaviour)")
    p.add_argument("--resume", action="store_true",
                   help="reuse questions this model already finished; run only the rest")
    a = p.parse_args()

    df = load()
    expected = {qid: fn(df) for qid, (_, fn, _) in QUESTIONS.items()}

    if a.expected:
        for qid, (q, _, kind) in QUESTIONS.items():
            print(f"{qid} [{kind}] {expected[qid]!r}\n    {q}")
        return

    if a.grade:
        question, summary = summary_from_run_dir(a.grade)
        qid = next((k for k, (q, _, _) in QUESTIONS.items() if q == question), None)
        if not qid:
            sys.exit(f"question in {a.grade} is not in the check set: {question!r}")
        ok, why = grade(QUESTIONS[qid][2], expected[qid], summary)
        print(f"{qid}: {'PASS' if ok else 'FAIL'} - {why}")
        return

    from agent import run_agent
    from llm import DEFAULT_MODELS

    results = []
    todo = a.only or list(QUESTIONS)
    models = (a.model or DEFAULT_MODELS[a.provider]).split(",")
    done = finished_runs(a.runs_dir, models, preload=not a.no_preload) if a.resume else {}
    try:
        for qid in todo:
            question, _, kind = QUESTIONS[qid]
            if question in done:
                run_dir, end = done[question]
                ok, why = grade(kind, expected[qid], end)
                results.append({"id": qid, "pass": ok, "why": why, "expected": expected[qid],
                                "answer": (end["final"] or {}).get("answer"),
                                "status": end["status"], "wall_time_s": end["wall_time_s"],
                                "tokens": end["tokens"]["total"],
                                "cost_usd": end["est_cost_usd"], "run_dir": run_dir,
                                "reused": True})
                print(f"{qid}: reused {run_dir}: {'PASS' if ok else 'FAIL'} - {why}")
                continue
            print(f"\n=== {qid} ({models[0]}): {question}", flush=True)
            s = run_agent(str(CSV), question, provider=a.provider, model=models[0],
                          effort=a.effort, runs_dir=a.runs_dir, preload_profile=not a.no_preload)
            while s["status"] == "quota_exhausted" and len(models) > 1:
                models.pop(0)  # this model is done for the day; same question, next model
                print(f"  quota used up; switching to {models[0]}", flush=True)
                s = run_agent(str(CSV), question, provider=a.provider, model=models[0],
                              effort=a.effort, runs_dir=a.runs_dir, preload_profile=not a.no_preload)
            ok, why = grade(kind, expected[qid], s)
            results.append({"id": qid, "pass": ok, "why": why, "expected": expected[qid],
                            "answer": (s["final"] or {}).get("answer"), "status": s["status"],
                            "wall_time_s": s["wall_time_s"], "tokens": s["tokens"]["total"],
                            "cost_usd": s["est_cost_usd"], "run_dir": s["run_dir"]})
            print(f"{'PASS' if ok else 'FAIL'} - {why}  ({s['wall_time_s']:.1f}s, "
                  f"{s['tokens']['total']} tokens)", flush=True)
            if s["status"] == "auth_error":
                print("\nAPI key rejected: stopping instead of failing every question the same "
                      "way. Fix the key and run again with --resume.")
                break
            if s["status"] == "quota_exhausted":
                print("\nQuota used up: stopping instead of failing the remaining questions "
                      "the same way. Re-run them after the reset with --only.")
                break
    except KeyboardInterrupt:
        print("\nStopped from the keyboard; saving the results so far.")

    passed = sum(r["pass"] for r in results)
    priced = [r["cost_usd"] for r in results if r["cost_usd"] is not None]
    unpriced = len(results) - len(priced)
    cost = (f"est. ${sum(priced):.4f} at paid-tier prices" if not unpriced else
            f"est. ${sum(priced):.4f} for {len(priced)} priced runs, cost UNKNOWN for "
            f"{unpriced} runs on unpriced models")
    print(f"\n{passed}/{len(results)} passed ({len(todo) - len(results)} not run), "
          f"{sum(r['tokens'] for r in results)} tokens, {cost}, "
          f"{sum(r['wall_time_s'] for r in results):.0f}s")
    if not results:
        return
    out = Path(a.runs_dir) / f"check_{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"results: {out}")


if __name__ == "__main__":
    main()
