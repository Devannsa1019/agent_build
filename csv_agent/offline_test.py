"""Offline test: exercises the tools, the harness rules, the loop, the Gemini backend
and the logs with a scripted fake model. No API key or network needed.

The fake replaces only the network call; responses are real google-genai SDK
objects, so the backend's parsing, history and tool-result formatting are tested.

Run: python csv_agent/offline_test.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import httpx2  # noqa: E402
from google.genai import errors, types  # noqa: E402

import agent  # noqa: E402
import llm  # noqa: E402
from check import CSV, QUESTIONS, grade, load  # noqa: E402
from tools import CsvDatabase, ToolError  # noqa: E402

# ---- tools on their own
db = CsvDatabase(CSV)
d = db.describe_table()
region = next(c for c in d["columns"] if c["column"] == "region")
assert "' North'" in region["values"] and "'north'" in region["values"], "messy regions visible"
assert db.run_sql("SELECT COUNT(*) FROM orders")["rows"] == [[1500]]
for bad in ["DELETE FROM orders", "SELECT 1; DROP TABLE orders", "SELECT nope FROM orders"]:
    try:
        db.run_sql(bad)
        raise AssertionError(f"should have failed: {bad}")
    except ToolError:
        pass
try:  # runaway query is stopped by the timeout
    db.run_sql("WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n) SELECT COUNT(*) FROM n")
    raise AssertionError("timeout did not fire")
except ToolError as e:
    assert "stopped" in str(e)
raw_north = db.run_sql("SELECT COUNT(*) FROM orders WHERE status='completed' AND region='North'")
print("tools ok; naive region='North' count =", raw_north["rows"][0][0], "(true answer 418)")

# ---- full loop: real GeminiBackend, scripted responses
SQL = "SELECT COUNT(*) FROM orders WHERE status='completed' AND LOWER(TRIM(region))='north'"
script = [
    "RATE_LIMIT",                                   # 429 once -> backend waits and retries
    [("describe_table", {})],                       # rule broken: no plan yet
    [("record_plan", {"steps": ["inspect schema", "count normalised North completed"]})],
    [("describe_table", {})],
    [("run_sql", {"purpose": "count", "query": SQL})],
    [],                                             # stops without submitting -> reminder
    [("submit_answer", {"answerable": True, "answer": "418 completed orders.", "sql": SQL})],
]
seen_contents = []
seen_systems = []


def fake_generate(*, model, contents, config):
    step = script.pop(0)
    seen_contents.append(len(contents))
    seen_systems.append(config.system_instruction)
    if step == "RATE_LIMIT":
        raise errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                                 "message": "quota"}})
    if step == "UNAVAILABLE":  # the error the first live run actually hit
        raise errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE",
                                                 "message": "high demand"}})
    if step == "BOOM":
        raise ValueError("simulated bug")
    if step == "DAILY_QUOTA":  # the error the second live run hit, trimmed
        raise errors.ClientError(429, {"error": {
            "code": 429, "status": "RESOURCE_EXHAUSTED",
            "message": "You exceeded your current quota.\n* Quota exceeded for metric: "
                       "generate_content_free_tier_requests, limit: 20, model: gemini-3.8-flash",
            "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo",
                         "retryDelay": "79530s"}]}})
    if step == "BADKEY":  # what the live run got from a mistyped key
        raise errors.ClientError(400, {"error": {
            "code": 400, "status": "INVALID_ARGUMENT",
            "message": "API key not valid. Please pass a valid API key."}})
    if step == "NETWORK":
        raise httpx2.ConnectError("[WinError 10054] connection forcibly closed")
    parts = [types.Part(text="thinking about the next step", thought=True)]
    parts += [types.Part(function_call=types.FunctionCall(name=n, args=a)) for n, a in step]
    if not step:
        parts.append(types.Part(text="I think it's 418."))
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts),
                                    finish_reason=types.FinishReason.STOP)],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=1000, candidates_token_count=80, thoughts_token_count=20),
        model_version=model,
    )


os.environ.setdefault("GEMINI_API_KEY", "offline-test-dummy")
llm.GeminiBackend.RETRY_WAITS_S = [0, 0, 0, 0, 0]
_orig_init = llm.GeminiBackend.__init__


def _patched_init(self, *a, **kw):
    _orig_init(self, *a, **kw)
    self.client.models.generate_content = fake_generate


llm.GeminiBackend.__init__ = _patched_init

with tempfile.TemporaryDirectory() as tmp:
    s = agent.run_agent(str(CSV), QUESTIONS["q3"][0], provider="gemini", runs_dir=tmp,
                        verbose=False, preload_profile=False)
    events = [json.loads(x) for x in (Path(s["run_dir"]) / "run.jsonl").open()]
    kinds = [e["event"] for e in events]
    md = (Path(s["run_dir"]) / "run.md").read_text()

assert s["status"] == "answered", s
assert kinds[0] == "run_start" and kinds[-1] == "run_end"
assert kinds.count("model_call") == 6 and "plan" in kinds
notes = [e["message"] for e in events if e["event"] == "harness_note"]
assert any("retrying" in n for n in notes) and any("reminding" in n for n in notes), notes
# the retry is logged when the wait starts, i.e. before the turn's model_call event
assert kinds.index("harness_note") < kinds.index("model_call"), kinds
first_tool = next(e for e in events if e["event"] == "tool_call")
assert first_tool["is_error"] and "record_plan" in first_tool["output"]
# history grows: user msg, then +2 per tool turn (reply + results), +2 for the reminder turn
assert seen_contents == [1, 1, 3, 5, 7, 9, 11], seen_contents
assert s["tokens"]["input"] == 6000 and s["tokens"]["output"] == 600, s["tokens"]
assert s["est_cost_usd"] > 0 and s["unpriced_tokens"] == {}

# ---- Phase 2 bug: a model with no price must give an UNKNOWN cost, never $0
from runlog import RunLog  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    rl = RunLog(Path(tmp), "pricing")
    rl.start(question="pricing", csv_path="x", config={})
    usage = {"input": 1000, "output": 100, "cache_read": 0, "cache_write": 0}
    rl.model_call(turn=1, model="gemini-3.5-flash-lite", duration_s=1, usage=usage,
                  stop_reason="tool_use", thinking=[], text=[], tool_uses=[])
    rl.model_call(turn=2, model="some-unpriced-model", duration_s=1, usage=usage,
                  stop_reason="end_turn", thinking=[], text=[], tool_uses=[])
    end = rl.finish(status="no_answer", final=None)
    price_md = (rl.dir / "run.md").read_text(encoding="utf-8")
assert end["est_cost_usd"] is None, end
assert end["unpriced_tokens"] == {"some-unpriced-model": 1100}, end
assert "unknown: no price for some-unpriced-model (1100 tokens)" in price_md
assert "$0.0000" not in price_md
print("pricing ok: unpriced model reported as unknown, not $0")
assert "Reasoning summary:** thinking about the next step" in md
ok, why = grade("number", QUESTIONS["q3"][1](load()), s)
assert ok, why
print("loop ok:", kinds)
print("grade:", ok, why)

# ---- failure paths: every one must still end the log with run_end
_real_sleep = llm.time.sleep


def run_scenario(steps, sleep=None, preload=False):
    script[:] = steps
    if sleep:
        llm.time.sleep = sleep
    raised = None
    with tempfile.TemporaryDirectory() as tmp:
        try:
            agent.run_agent(str(CSV), "scenario", provider="gemini", runs_dir=tmp, verbose=False,
                            preload_profile=preload)
        except KeyboardInterrupt as e:
            raised = e
        run_dir = next(Path(tmp).iterdir())
        evs = [json.loads(x) for x in (run_dir / "run.jsonl").open()]
    llm.time.sleep = _real_sleep
    assert evs[-1]["event"] == "run_end", [e["event"] for e in evs]
    return evs, raised


# 503 on every attempt: retries run out -> api_error, each wait logged
evs, _ = run_scenario(["UNAVAILABLE"] * 6)
assert evs[-1]["status"] == "api_error", evs[-1]
assert sum("retrying" in e.get("message", "") for e in evs) == 5

# Ctrl+C during a retry wait (what happened on the first live run) -> interrupted, re-raised
def _interrupt(_):
    raise KeyboardInterrupt


evs, raised = run_scenario(["UNAVAILABLE"], sleep=_interrupt)
assert evs[-1]["status"] == "interrupted" and isinstance(raised, KeyboardInterrupt)

# a bug in our own code -> crashed, traceback in the log, no exception escapes
evs, _ = run_scenario(["BOOM"])
assert evs[-1]["status"] == "crashed"
assert any("simulated bug" in e.get("message", "") for e in evs)
print("failure paths ok: api_error, interrupted, crashed all end with run_end")


# daily quota: stop at once, no sleeping, no retry
def _no_sleep(_):
    raise AssertionError("must not wait on a daily quota")


evs, _ = run_scenario(["DAILY_QUOTA", "SHOULD_NOT_BE_REACHED"], sleep=_no_sleep)
assert evs[-1]["status"] == "quota_exhausted", evs[-1]
assert script == ["SHOULD_NOT_BE_REACHED"], "made a second request after a daily-quota error"
assert any("retry in 22.1 h" in e.get("message", "") for e in evs)

# dropped connection: retried like a 503, not reported as our own crash
SUBMIT = [("submit_answer", {"answerable": False, "answer": "no delivery data", "sql": ""})]
evs, _ = run_scenario(["NETWORK", [("record_plan", {"steps": ["decline"]})], SUBMIT])
assert evs[-1]["status"] == "answered", evs[-1]
assert any("network error ConnectError" in e.get("message", "") for e in evs)

# independent tools in one turn run in order: plan + describe together saves a request
evs, _ = run_scenario([[("record_plan", {"steps": ["look", "answer"]}), ("describe_table", {})],
                       [("run_sql", {"purpose": "count", "query": "SELECT COUNT(*) FROM orders"})],
                       [("submit_answer", {"answerable": True, "answer": "1500 rows",
                                           "sql": "SELECT COUNT(*) FROM orders"})]])
assert evs[-1]["status"] == "answered" and evs[-1]["model_calls"] == 3, evs[-1]
assert not any(e.get("is_error") for e in evs if e["event"] == "tool_call")
print("quota, network and batching paths ok")

# invalid key: no retry, its own status so check.py can stop the batch
evs, _ = run_scenario(["BADKEY", "SHOULD_NOT_BE_REACHED"], sleep=_no_sleep)
assert evs[-1]["status"] == "auth_error", evs[-1]
assert script == ["SHOULD_NOT_BE_REACHED"]
print("invalid key ok: auth_error, no retry")

# ---- Phase 2 feature: the profile is preloaded, so the model can plan AND query in turn 1
seen_systems.clear()
SQL1 = "SELECT COUNT(*) FROM orders WHERE status = 'completed'"
evs, _ = run_scenario([[("record_plan", {"steps": ["count completed"]}),
                        ("run_sql", {"purpose": "count", "query": SQL1})],
                       [("submit_answer", {"answerable": True, "answer": "1293", "sql": SQL1})]],
                      preload=True)
tools_logged = [e for e in evs if e["event"] == "tool_call"]
assert evs[0]["config"]["preload_profile"] is True
assert tools_logged[0]["name"] == "describe_table" \
    and tools_logged[0]["input"] == {"called_by": "harness (preload)"}, tools_logged[0]
assert not any(t["is_error"] for t in tools_logged), "run_sql in turn 1 must be allowed"
assert evs[-1]["status"] == "answered" and evs[-1]["model_calls"] == 2, evs[-1]
assert "TABLE PROFILE" in seen_systems[0] and "' North'" in seen_systems[0]
assert seen_systems[0] == seen_systems[1], "system prompt must not change between turns"
print("preload feature ok: profile in system prompt, logged, 2 model calls")
print("ALL OFFLINE CHECKS PASSED")
