"""Run log: every run writes two files into runs/<run_id>/

  run.jsonl - one JSON event per line, for scripts (check.py reads it)
  run.md    - the same events as a readable transcript, for people

Both are appended and flushed event by event, so a run that crashes halfway
still leaves a log up to the point it died.
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

# Paid-tier USD per million tokens, from each provider's price page (checked 2026-12-02).
# On Gemini's free tier the real cost is $0; the estimate shows what the run would cost
# on a paid plan. Where a cache price isn't listed, cache tokens are priced as input
# (an overestimate). A model not listed has an UNKNOWN cost: the log says so and counts
# its tokens, and never adds it as $0 (Phase 2 bug: unpriced runs reported "$0.0000").
PRICES = {
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write": 5.00},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10, "cache_write": 2.50},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125},
    # Gemini: Standard (paid) tier from aistudio.google.com/docs/pricing, read 2026-12-02.
    # Implicit caching only, so there is no cache-write price.
    "gemini-4-hydrogen": {"input": 1.50, "output": 7.50, "cache_read": 0.075, "cache_write": 0},
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75, "cache_read": 0.075, "cache_write": 0},
    "gemini-3.6-flash": {"input": 0.75, "output": 3.75, "cache_read": 0.075, "cache_write": 0},
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50, "cache_read": 0.03, "cache_write": 0},
    "gemini-3.1-flash-lite": {"input": 0.25, "output": 1.50, "cache_read": 0.025, "cache_write": 0},
    # 3.8-flash and 3.6-flash double on 2027-01-01 (1.50 / 7.50 / 0.15)
}


def _price(model: str) -> dict | None:
    # match "gemini-3.8-flash-001" etc. to its base entry
    key = next((k for k in PRICES if model == k or model.startswith(k + "-")), None)
    if not key:
        return None
    p = PRICES[key]
    return {k: p.get(k, p["input"]) for k in ("input", "output", "cache_read", "cache_write")}


def _short(value, limit: int = 4000) -> str:
    text = value if isinstance(value, str) else json.dumps(value, indent=2, default=str)
    return text if len(text) <= limit else text[:limit] + f"\n... [{len(text) - limit} more chars]"


class RunLog:
    def __init__(self, root: Path, question: str):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        slug = re.sub(r"\W+", "-", question.lower()).strip("-")[:40]
        self.run_id = f"{stamp}_{slug}"
        self.dir = root / self.run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self._jsonl = (self.dir / "run.jsonl").open("a", encoding="utf-8")
        self._md = (self.dir / "run.md").open("a", encoding="utf-8")
        self.t0 = time.perf_counter()
        self.usage = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
        self.cost_usd = 0.0
        self.unpriced: dict[str, int] = {}  # model -> tokens we have no price for
        self.model_calls = 0
        self.tool_calls = 0

    # ---------------------------------------------------------------- plumbing

    def _elapsed(self) -> float:
        return round(time.perf_counter() - self.t0, 3)

    def event(self, kind: str, **data) -> None:
        record = {"t": self._elapsed(), "event": kind, **data}
        self._jsonl.write(json.dumps(record, default=str) + "\n")
        self._jsonl.flush()

    def md(self, text: str) -> None:
        self._md.write(text + "\n")
        self._md.flush()

    # ------------------------------------------------------------------ events

    def start(self, *, question: str, csv_path: str, config: dict) -> None:
        self.event("run_start", run_id=self.run_id, question=question, csv=csv_path,
                   started_at=datetime.now(timezone.utc).isoformat(), config=config)
        self.md(f"# Run {self.run_id}\n")
        self.md(f"**Question:** {question}  \n**CSV:** `{csv_path}`  \n"
                f"**Config:** `{json.dumps(config)}`\n")

    def model_call(self, *, turn: int, model: str, duration_s: float, usage: dict,
                   stop_reason: str, thinking: list[str], text: list[str],
                   tool_uses: list[dict]) -> None:
        u = {k: int(usage.get(k, 0)) for k in ("input", "output", "cache_read", "cache_write")}
        price = _price(model)
        cost = sum(u[k] * price[k] for k in u) / 1e6 if price else None
        for k in u:
            self.usage[k] += u[k]
        if cost is None:
            self.unpriced[model] = self.unpriced.get(model, 0) + sum(u.values())
        else:
            self.cost_usd += cost
        self.model_calls += 1
        self.event("model_call", turn=turn, model=model, duration_s=round(duration_s, 3),
                   stop_reason=stop_reason, usage=u, cost_usd=cost,
                   thinking=thinking, text=text, tool_uses=tool_uses)
        self.md(f"\n## Turn {turn} - model call ({duration_s:.1f}s, model `{model}`)\n")
        self.md(f"tokens: in {u['input']}, out {u['output']}, cache read {u['cache_read']}, "
                f"cache write {u['cache_write']} | stop: `{stop_reason}`"
                + (f" | ~${cost:.4f}" if cost is not None else ""))
        for t in thinking:
            if t.strip():
                self.md("\n> **Reasoning summary:** " + t.strip().replace("\n", "\n> "))
        for t in text:
            if t.strip():
                self.md(f"\n**Model said:** {t.strip()}")

    def plan(self, steps: list[str], revision: int) -> None:
        self.event("plan", revision=revision, steps=steps)
        label = "Plan" if revision == 1 else f"Plan (revision {revision})"
        self.md(f"\n### {label}\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1)))

    def tool_call(self, *, name: str, tool_input: dict, output, is_error: bool,
                  duration_s: float) -> None:
        self.tool_calls += 1
        self.event("tool_call", name=name, input=tool_input, output=output,
                   is_error=is_error, duration_s=round(duration_s, 4))
        flag = " **ERROR**" if is_error else ""
        self.md(f"\n### Tool call: `{name}`{flag} ({duration_s * 1000:.0f} ms)")
        if tool_input:
            self.md("Input:\n```json\n" + _short(tool_input) + "\n```")
        self.md("Output:\n```\n" + _short(output) + "\n```")

    def note(self, message: str) -> None:
        """Harness decisions that are not tool calls (nudges, guards, limits)."""
        self.event("harness_note", message=message)
        self.md(f"\n> **Harness:** {message}")

    def finish(self, *, status: str, final: dict | None) -> dict:
        summary = {
            "status": status,
            "final": final,
            "wall_time_s": self._elapsed(),
            "model_calls": self.model_calls,
            "tool_calls": self.tool_calls,
            "tokens": dict(self.usage, total=sum(self.usage.values())),
            # None, not 0, when any turn ran on a model without a price
            "est_cost_usd": None if self.unpriced else round(self.cost_usd, 5),
            "unpriced_tokens": self.unpriced,
        }
        self.event("run_end", **summary)
        self.md("\n## Final output\n")
        if final:
            self.md(f"**Answerable:** {final['answerable']}  \n**Answer:** {final['answer']}")
            if final.get("sql"):
                self.md("\n**SQL that produced it:**\n```sql\n" + final["sql"] + "\n```")
                self.md("Re-run result:\n```\n" + _short(final.get("sql_result")) + "\n```")
        else:
            self.md(f"No answer submitted. Status: `{status}`")
        self.md("\n## Cost\n")
        u = self.usage
        cost_cell = (f"${self.cost_usd:.4f}" if not self.unpriced else
                     "unknown: no price for " + ", ".join(
                         f"{m} ({n} tokens)" for m, n in self.unpriced.items()))
        self.md(f"| status | wall time | model calls | tool calls | input | output | cache read | "
                f"cache write | est. cost (paid tier) |\n|---|---|---|---|---|---|---|---|---|\n"
                f"| {status} | {summary['wall_time_s']:.1f}s | {self.model_calls} | "
                f"{self.tool_calls} | {u['input']} | {u['output']} | {u['cache_read']} | "
                f"{u['cache_write']} | {cost_cell} |")
        self._jsonl.close()
        self._md.close()
        return summary
