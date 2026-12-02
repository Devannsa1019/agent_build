# CSV question agent

Ask a question about a CSV file and get back the answer together with the SQL query that
produced it, so anyone can re-run the query and check. If the data can't answer the
question, the agent says so instead of guessing. Every run writes a log a stranger can follow.

## Run it in three commands

You need Python 3.11 or newer and a free Gemini API key from
[aistudio.google.com/apikey](https://aistudio.google.com/apikey).

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-key"        # Windows PowerShell: $env:GEMINI_API_KEY="your-key"
python csv_agent/agent.py --csv data/orders.csv --question "How many completed orders came from the North region?"
```

It prints the answer (418), the SQL, the time and tokens used, and the path to the run's log
in `runs/`. A virtual environment (`python -m venv .venv`) is optional but keeps the packages
out of your system Python.

## More commands

```bash
python csv_agent/offline_test.py           # every code path, no API key needed
python csv_agent/check.py                  # 25 questions graded against pandas answers
python csv_agent/analyze_runs.py           # summarise every log in runs/
python data/make_data.py                   # regenerate data/orders.csv (fixed seed)
```

Useful flags on `agent.py` and `check.py`:

- `--model` picks the Gemini model. `check.py` also takes a comma-separated list and moves to
  the next model when one runs out of its daily free quota.
- `--no-preload` turns off the Phase 2 feature, for before/after comparisons.
- `--resume` (check.py) skips questions already answered.
- `--provider anthropic` runs on Anthropic's API instead. It needs `pip install anthropic`,
  an `ANTHROPIC_API_KEY` and paid credits, so it is left out of `requirements.txt`.

On Windows, `.\run_check.ps1` runs `check.py` and asks for the key with the input hidden.

## How it works

1. The CSV is loaded into an in-memory, read-only SQLite table. The model never reads the file.
2. The harness gives the model a profile of the table: columns, types, NULL counts, min/max,
   and every distinct value of the small columns (so `' north'` and `'North'` look different).
3. The model has four tools: `record_plan`, `describe_table`, `run_sql` (SELECT only, 5 s
   timeout, 50 rows) and `submit_answer`. The code enforces plan first, then queries.
4. When the model submits, the harness re-runs its SQL and stores the result itself, so the
   answer is backed by code, not by the model's words.
5. Every run writes `run.md` (for people) and `run.jsonl` (for scripts): the input, the plan,
   each tool call with its input and output, the final answer, time, tokens and cost.

Failures are named, logged and bounded: errors the model can fix go back to it; 503s and
per-minute limits are retried up to six times with each wait logged; a daily quota or a bad
key stops the run at once.

## What changed in Phase 2

Reading the logs of 25 varied inputs (all answered correctly) led to two changes:

- **Bug fixed.** Runs on models without a price were logged as costing $0, so a batch that
  cost $0.2553 reported $0.0487. An unknown cost is now reported as unknown, with its token
  count, and the analyzer re-prices old logs from their tokens.
- **Feature added.** `describe_table` ran in every run with identical output and was re-sent on
  every later turn, so the harness now loads the profile once into the system prompt. On the
  same model and inputs: turns per question 5.8 to 3.5, input tokens down 41%, all still correct.

## Layout

| Path | What it is |
| --- | --- |
| `csv_agent/agent.py` | the agent loop, prompts, tool definitions and harness rules |
| `csv_agent/llm.py` | model backends (Gemini by default), retries |
| `csv_agent/tools.py` | CSV to SQLite, `describe_table`, `run_sql` |
| `csv_agent/runlog.py` | the run logs, token and cost accounting |
| `csv_agent/check.py` | the 25 questions, expected answers, grader |
| `csv_agent/analyze_runs.py` | per-run summary and before/after comparison across logs |
| `csv_agent/offline_test.py` | scripted tests, no API key |
| `data/orders.csv` | 1,500 synthetic orders, deliberately messy |
| `demo/show_cost_bug.py` | the Phase 2 bug from real logs (needs the original `runs/`) |
