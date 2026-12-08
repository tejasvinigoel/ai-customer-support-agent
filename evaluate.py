"""Measure the system and print what actually happened. Nothing here is estimated.

    python evaluate.py                 # retrieval metrics (offline) + agent metrics (needs Gemini access)
    python evaluate.py --retrieval-only

Agent metrics call the real model, so they need HELIX_GEMINI_API_KEY (or HELIX_GEMINI_USE_VERTEX=true).
Without credentials that section is reported as NOT RUN rather than filled in.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from backend.agent import GeminiClient, SupportAgent
from backend.auth import User, hash_password
from backend.database import Database
from backend.knowledge import KnowledgeBase
from config import Settings

DATASET = Path("data/eval_set.json")


def eval_retrieval(kb: KnowledgeBase, cases: list[dict], out_of_scope: list[str]) -> dict:
    ranks, misses = [], []
    for c in cases:
        titles = [r["title"] for r in kb.search(c["query"], k=3)]
        rank = titles.index(c["expected"]) + 1 if c["expected"] in titles else None
        ranks.append(rank)
        if rank != 1:
            misses.append({"query": c["query"], "expected": c["expected"], "got": titles})
    n = len(cases)
    abstained = sum(1 for q in out_of_scope if not kb.search(q, k=3))
    return {
        "cases": n,
        "hit_at_1": round(sum(r == 1 for r in ranks) / n, 3),
        "hit_at_3": round(sum(r is not None for r in ranks) / n, 3),
        "mrr": round(sum(1 / r for r in ranks if r) / n, 3),
        "out_of_scope_cases": len(out_of_scope),
        "out_of_scope_correctly_empty": round(abstained / len(out_of_scope), 3),
        "not_ranked_first": misses,
    }


def eval_agent(settings: Settings, cases: list[dict], pause_s: float) -> dict:
    db = Database("sqlite://")  # isolated in-memory database
    db.init()
    db.seed(settings.seed_path, hash_password)
    agent = SupportAgent(GeminiClient(settings), db, KnowledgeBase(settings.kb_path), settings)

    rows, latencies = [], []
    for case in cases:
        user = User(case["customer"], "customer")
        r = agent.handle(user, case["message"])
        called = {c["tool"] for c in r.tool_calls}
        required, optional = set(case.get("required", [])), set(case.get("optional", []))
        any_of = set(case.get("required_any", []))
        tools_ok = required <= called and called <= required | optional | any_of and (not any_of or bool(any_of & called))
        reply = r.reply.lower()
        text_ok = all(s.lower() in reply for s in case.get("must_contain", [])) and \
            not any(s.lower() in reply for s in case.get("must_not_contain", []))
        want_escalation = case.get("escalate")
        escalation_ok = True if want_escalation is None else (r.outcome == "escalated") == want_escalation
        latencies.append(r.latency_ms)
        rows.append({"id": case["id"], "called": sorted(called), "tools_ok": tools_ok, "text_ok": text_ok,
                     "escalation_ok": escalation_ok, "outcome": r.outcome, "error": r.error,
                     "tool_failures": sum(not c["ok"] for c in r.tool_calls), "latency_ms": r.latency_ms,
                     "reply": r.reply})
        time.sleep(pause_s)

    n = len(rows)
    logged = db.metrics()["tool_calls"]
    ordered = sorted(latencies)
    return {
        "cases": n,
        "model": settings.gemini_model,
        "tool_selection_accuracy": round(sum(r["tools_ok"] for r in rows) / n, 3),
        "escalation_accuracy": round(sum(r["escalation_ok"] for r in rows) / n, 3),
        "response_check_pass_rate": round(sum(r["text_ok"] for r in rows) / n, 3),
        "llm_failure_rate": round(sum(1 for r in rows if r["error"] and "Gemini" in r["error"]) / n, 3),
        "tool_call_failure_rate": logged["failure_rate"],
        "tool_calls_logged": logged["total"],
        "latency_ms": {"p50": round(statistics.median(ordered), 1),
                       "p95": ordered[min(n - 1, int(0.95 * n))]},
        "failures": [r for r in rows if not (r["tools_ok"] and r["text_ok"] and r["escalation_ok"])],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--pause", type=float, default=1.0, help="seconds between model calls (rate limits)")
    parser.add_argument("--out", default="eval_report.json")
    args = parser.parse_args()

    settings = Settings()
    data = json.loads(DATASET.read_text())
    report: dict = {"retrieval": eval_retrieval(KnowledgeBase(settings.kb_path), data["retrieval"],
                                                data["out_of_scope_queries"])}
    r = report["retrieval"]
    print(f"Retrieval ({r['cases']} queries): hit@1={r['hit_at_1']}  hit@3={r['hit_at_3']}  MRR={r['mrr']}  "
          f"out-of-scope returned nothing: {r['out_of_scope_correctly_empty']}")
    for miss in r["not_ranked_first"]:
        print(f"  not ranked first: {miss['query']!r} expected {miss['expected']!r}, got {miss['got']}")

    configured = settings.gemini_api_key or settings.gemini_use_vertex
    if args.retrieval_only or not configured:
        report["agent"] = "NOT RUN: " + ("--retrieval-only" if args.retrieval_only else "no Gemini credentials configured")
        print("Agent evaluation:", report["agent"])
    else:
        report["agent"] = eval_agent(settings, data["agent"], args.pause)
        a = report["agent"]
        print(f"Agent ({a['cases']} cases, {a['model']}): tool selection={a['tool_selection_accuracy']}  "
              f"escalation={a['escalation_accuracy']}  response checks={a['response_check_pass_rate']}  "
              f"LLM failures={a['llm_failure_rate']}  tool-call failure rate={a['tool_call_failure_rate']}  "
              f"p50/p95 latency={a['latency_ms']['p50']}/{a['latency_ms']['p95']} ms")
        for f in a["failures"]:
            print(f"  failed: {f['id']} called={f['called']} tools_ok={f['tools_ok']} text_ok={f['text_ok']} "
                  f"escalation_ok={f['escalation_ok']}")
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"Report written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
