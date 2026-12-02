"""CSV question agent.

OUTCOME: Given a CSV file and a question about it, return the answer together
with one SQL query whose result, when re-run on that CSV, is that answer; or,
if the CSV cannot answer the question, say so and why.

Usage:
  python csv_agent/agent.py --csv data/orders.csv --question "How many orders were refunded?"
  python csv_agent/agent.py ... --provider anthropic        # Claude instead of Gemini
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from llm import BACKENDS, DEFAULT_MODELS, QuotaExhausted  # noqa: E402
from runlog import RunLog  # noqa: E402
from tools import CsvDatabase, ToolError  # noqa: E402

DEFAULT_PROVIDER = "gemini"

_RULES = """\
3. Use run_sql to compute. Before trusting a result, check for data problems that would \
change it: text values that differ only in case or spacing, NULLs, dates stored as text, \
duplicates. Handle them in the SQL rather than ignoring them.
4. Finish by calling submit_answer with the answer and ONE query whose result alone is the \
answer. The harness re-runs that query and records its output next to your answer, so the \
answer must be exactly what the query returns (same rounding, same rows). You do not need \
to run that query yourself first just to test it.

Tools you call in one turn run in the order you list them. Each turn is a model request, \
so call tools together when they don't depend on each other's results.

If the question needs data the table does not have, do not guess: call submit_answer with \
answerable=false, an empty sql, and say which data is missing. If the question is ambiguous, \
choose the most reasonable reading and state the assumption in the answer.
"""

SYSTEM_PROMPT = """\
You answer questions about one CSV file that has been loaded into a SQLite table.
You cannot see the file; you learn about it only through your tools.

How to work:
1. Call record_plan first with a short plan for this question. If what you learn changes \
the plan, call record_plan again with the revised plan.
2. Call describe_table to see the columns, types, NULL counts and value profiles; you can \
call it in the same turn as record_plan.
""" + _RULES

# Feature (Phase 2): the harness retrieves the table profile once and puts it here, so the
# model starts with it. Logs showed describe_table in 26/26 runs, always first, with the same
# 2,706-char output, re-sent in 116 later turns; and 15/93 queries re-asked what it showed.
PRELOADED_PROMPT = """\
You answer questions about one CSV file that has been loaded into a SQLite table.
You cannot see the file; you learn about it through the profile below and your tools.

TABLE PROFILE (retrieved by the harness with describe_table before this conversation):
{profile}

The profile already lists every distinct value, with its count, for columns with few \
values, plus NULL counts, min and max. Use it instead of querying those facts again.

How to work:
1. Call record_plan first with a short plan for this question. If what you learn changes \
the plan, call record_plan again with the revised plan.
2. In the same first turn, call run_sql with the queries your plan needs: the profile \
already gives you the schema.
""" + _RULES

# Provider-neutral tool definitions; llm.py converts them to each provider's format.
TOOL_SPECS = [
    {
        "name": "record_plan",
        "description": "Record your plan for answering the question as a list of short steps. "
                       "Must be called before any other tool. Call again to revise the plan.",
        "parameters": {
            "type": "object",
            "properties": {"steps": {"type": "array", "items": {"type": "string"}}},
            "required": ["steps"],
        },
    },
    {
        "name": "describe_table",
        "description": "Return the table name, row count, each column's type, NULL count, distinct "
                       "count, and either every distinct value with its count (low-cardinality "
                       "columns) or min/max, plus 3 sample rows. Takes no arguments.",
        "parameters": None,
    },
    {
        "name": "run_sql",
        "description": "Run one read-only SQLite SELECT (or WITH ... SELECT) on the table. Returns "
                       "column names, up to 50 rows, and the total row count. Errors are returned "
                       "so you can fix the query.",
        "parameters": {
            "type": "object",
            "properties": {
                "purpose": {"type": "string",
                            "description": "One line: what this query is meant to find out."},
                "query": {"type": "string"},
            },
            "required": ["purpose", "query"],
        },
    },
    {
        "name": "submit_answer",
        "description": "Submit the final answer. Ends the run. For answerable questions, sql must "
                       "be one SELECT whose result is the answer; it is re-run and must succeed.",
        "parameters": {
            "type": "object",
            "properties": {
                "answerable": {"type": "boolean"},
                "answer": {"type": "string",
                           "description": "The answer in plain words, including any assumption."},
                "sql": {"type": "string", "description": "Empty string when answerable is false."},
            },
            "required": ["answerable", "answer", "sql"],
        },
    },
]


class Harness:
    """Executes tool calls and enforces the protocol (plan -> describe -> query -> submit)."""

    def __init__(self, db: CsvDatabase, log: RunLog):
        self.db = db
        self.log = log
        self.plan_revisions = 0
        self.described = False
        self.final: dict | None = None

    def execute(self, name: str, args: dict):
        if name != "record_plan" and self.plan_revisions == 0:
            raise ToolError("Call record_plan with your plan before using other tools.")
        if name == "record_plan":
            steps = [s for s in args.get("steps", []) if str(s).strip()]
            if not steps:
                raise ToolError("The plan needs at least one step.")
            self.plan_revisions += 1
            self.log.plan(steps, self.plan_revisions)
            return {"recorded": True, "revision": self.plan_revisions}
        if name == "describe_table":
            self.described = True
            return self.db.describe_table()
        if name == "run_sql":
            if not self.described:
                raise ToolError("Call describe_table before writing SQL, so the query uses the "
                                "real column names and values.")
            if not args.get("query"):
                raise ToolError("run_sql needs a query.")
            return self.db.run_sql(args["query"])
        if name == "submit_answer":
            sql = str(args.get("sql", "")).strip()
            if "answerable" not in args or "answer" not in args:
                raise ToolError("submit_answer needs answerable, answer and sql.")
            if args["answerable"]:
                if not sql:
                    raise ToolError("An answerable answer needs the SQL query that produced it.")
                result = self.db.run_sql(sql)  # a failing query goes back to the model to fix
                self.final = {"answerable": True, "answer": args["answer"], "sql": sql,
                              "sql_result": result}
            else:
                self.final = {"answerable": False, "answer": args["answer"], "sql": "",
                              "sql_result": None}
            return {"accepted": True}
        raise ToolError(f"Unknown tool: {name}")


def run_agent(csv_path: str, question: str, *, provider: str = DEFAULT_PROVIDER,
              model: str | None = None, effort: str = "medium", max_turns: int = 15,
              runs_dir: str | Path = "runs", verbose: bool = True,
              preload_profile: bool = True) -> dict:
    model = model or DEFAULT_MODELS[provider]
    db = CsvDatabase(csv_path)
    if preload_profile:
        t = time.perf_counter()
        profile = db.describe_table()
        profile_s = time.perf_counter() - t
        system = PRELOADED_PROMPT.format(profile=json.dumps(profile, default=str))
    else:
        system = SYSTEM_PROMPT
    backend = BACKENDS[provider](model, effort, system, TOOL_SPECS)
    log = RunLog(Path(runs_dir), question)
    harness = Harness(db, log)

    def say(message: str) -> None:  # live progress, so a slow run never looks frozen
        if verbose:
            print(message, flush=True)

    def on_retry(message: str) -> None:  # logged the moment the wait starts, not after it
        log.note(f"Model API unavailable, retrying: {message}")
        say(f"  ... {message}")

    backend.on_retry = on_retry
    log.start(question=question, csv_path=str(csv_path),
              config={"provider": provider, "model": model, "effort": effort,
                      "max_turns": max_turns, "table": db.table, "rows": db.row_count,
                      "preload_profile": preload_profile})
    say(f"  log: {log.dir / 'run.md'}")
    if preload_profile:
        # logged as a tool call so the log still shows every fact the model was given
        log.note("Table profile retrieved by the harness and placed in the system prompt.")
        log.tool_call(name="describe_table", tool_input={"called_by": "harness (preload)"},
                      output=profile, is_error=False, duration_s=profile_s)
        harness.described = True

    backend.start(f"CSV file: {Path(csv_path).name} (loaded as table `{db.table}`)\n"
                  f"Question: {question}")
    status = "max_turns_reached"
    nudged = False
    interrupt: BaseException | None = None
    turn = 0
    try:
        for turn in range(1, max_turns + 1):
            t = time.perf_counter()
            say(f"  turn {turn}: waiting for {model} ...")
            mt = backend.call()
            say(f"  turn {turn}: {time.perf_counter() - t:.1f}s, {mt.stop_reason}"
                + (" -> " + ", ".join(c.name for c in mt.tool_calls) if mt.tool_calls else ""))
            log.model_call(turn=turn, model=mt.model, duration_s=time.perf_counter() - t,
                           usage=mt.usage, stop_reason=mt.stop_reason, thinking=mt.thinking,
                           text=mt.text,
                           tool_uses=[{"id": c.id, "name": c.name, "input": c.args}
                                      for c in mt.tool_calls])
            if mt.stop_reason == "refusal":
                status = "refused"
                log.note("Model refused; stopping.")
                break
            if mt.stop_reason == "max_tokens":
                status = "max_tokens"
                log.note("Response hit max_tokens; stopping rather than running a cut-off call.")
                break

            if not mt.tool_calls:
                if nudged:
                    status = "no_answer"
                    log.note("Model stopped twice without calling submit_answer; giving up.")
                    break
                nudged = True
                log.note(f"Model stopped without submit_answer (stop: {mt.stop_reason}); "
                         "reminding it once.")
                backend.add_user_text("Finish by calling submit_answer.")
                continue

            results = []
            for call in mt.tool_calls:
                t = time.perf_counter()
                try:
                    output, is_error = harness.execute(call.name, call.args), False
                except ToolError as e:
                    output, is_error = str(e), True
                log.tool_call(name=call.name, tool_input=call.args, output=output,
                              is_error=is_error, duration_s=time.perf_counter() - t)
                results.append((call, output, is_error))
            if harness.final:
                status = "answered"
                break
            backend.add_tool_results(results)
    # Every way out of the loop still writes run_end, so no log is left without an ending.
    except QuotaExhausted as e:
        status = "quota_exhausted"
        log.note(f"Quota used up on turn {turn}, not retrying: {e}")
        say(f"  quota used up: {e}")
    except backend.api_errors as e:
        code = getattr(e, "code", None) or getattr(e, "status_code", None)
        if code in (401, 403) or "API key not valid" in str(e) or "API_KEY_INVALID" in str(e):
            # a bad or unauthorised key fails every question the same way: say so plainly
            status = "auth_error"
            log.note(f"API key rejected on turn {turn}: {type(e).__name__}: {e}")
            say("  API key rejected: check the key and paste it again")
        else:
            status = "api_error"
            log.note(f"Model API error on turn {turn}, giving up: {type(e).__name__}: {e}")
            say(f"  API error: {e}")
    except KeyboardInterrupt as e:
        status = "interrupted"
        log.note(f"Stopped from the keyboard (Ctrl+C) during turn {turn}.")
        interrupt = e
    except Exception as e:  # a bug in our code: record it, let the caller move on
        status = "crashed"
        log.note(f"Unexpected error on turn {turn}:\n{traceback.format_exc()}")
        say(f"  crashed: {type(e).__name__}: {e} (traceback in the log)")

    summary = log.finish(status=status, final=harness.final)
    summary["run_dir"] = str(log.dir)
    if interrupt:
        raise interrupt  # stop the whole check too, after the log is complete
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--csv", required=True)
    p.add_argument("--question", required=True)
    p.add_argument("--provider", default=DEFAULT_PROVIDER, choices=sorted(BACKENDS))
    p.add_argument("--model", default=None, help="default: gemini-3.8-flash / claude-opus-5-5")
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--max-turns", type=int, default=15)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--no-preload", action="store_true",
                   help="don't put the table profile in the prompt (the pre-Phase-2 behaviour)")
    a = p.parse_args()
    try:
        s = _run_cli(a)
    except RuntimeError as e:  # e.g. no API key set: one clear line, not a traceback
        sys.exit(f"error: {e}")
    _print_summary(s)


def _run_cli(a):
    return run_agent(a.csv, a.question, provider=a.provider, model=a.model, effort=a.effort,
                     max_turns=a.max_turns, runs_dir=a.runs_dir,
                     preload_profile=not a.no_preload)


def _print_summary(s: dict) -> None:
    f = s["final"] or {}
    print(f"\nstatus: {s['status']}")
    print(f"answer: {f.get('answer', '-')}")
    if f.get("sql"):
        print(f"sql:    {f['sql']}")
    print(f"cost:   {s['wall_time_s']:.1f}s, {s['tokens']['total']} tokens, "
          + (f"~${s['est_cost_usd']:.4f} at paid-tier prices" if s["est_cost_usd"] is not None
             else f"cost unknown (no price for {', '.join(s['unpriced_tokens'])})"))
    print(f"log:    {s['run_dir']}/run.md")


if __name__ == "__main__":
    main()
