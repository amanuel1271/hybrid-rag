"""Eval on golden.json: retrieval (recall@1, recall@5, MRR per search mode; a hit means the exact
section that answers the question was retrieved, not just its document) and answers
(correct = contains every required fact; verified = passes the claim checker).

  python eval.py           retrieval + extractive answers (no LLM needed)
  python eval.py --llm     also Qwen answers, raw and behind the guardrail (needs Ollama)
  python eval.py --check   fail (exit 1) if any metric drops below eval_baseline.json
  python eval.py --multihop  use golden_multihop.json: each answer needs facts from 2 docs,
                             and retrieval only counts a hit when every needed doc is retrieved

Also prints per-stage latency (p50/p95). Not gated: CI machines vary too much for timing floors.
"""
import json
import re
import sys
from pathlib import Path

from fastapi.testclient import TestClient

import rag
import app as app_module
from app import app

HERE = Path(__file__).parent
MODES = ["vector", "keyword", "hybrid", "rerank"]
GOLDEN = json.loads((HERE / ("golden_multihop.json" if "--multihop" in sys.argv else "golden.json")).read_text())
BASELINE = HERE / "eval_baseline.json"
TOLERANCE = 0.005  # float noise only: any real drop on 35 questions is >= 1/35


def section_of(passage: dict) -> str:
    """'Customer Refunds - Lost parcels\n...' -> 'Lost parcels' (chunk() writes 'title - heading' on line 1)."""
    return passage["content"].partition("\n")[0].partition(" - ")[2]


def evaluate(client: TestClient, mode: str, k: int = 5) -> dict:
    hits1 = hitsk = rr = 0.0
    for case in GOLDEN:
        passages = client.get("/search", params={"q": case["question"], "mode": mode, "k": k}).json()
        if "section" in case:  # the exact section that answers it: another section of the same doc can't
            got = [(p["doc"], section_of(p)) for p in passages]
            needed = [(case["doc"], case["section"])]
        else:  # multi-hop set: every needed doc
            got = [p["doc"] for p in passages]
            needed = case.get("docs") or [case["doc"]]
        if all(n in got for n in needed):
            rank = max(got.index(n) for n in needed) + 1  # rank of the last one it needs
            hits1 += rank == 1
            hitsk += 1
            rr += 1 / rank
    n = len(GOLDEN)
    return {"recall@1": hits1 / n, f"recall@{k}": hitsk / n, "mrr": rr / n}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace(",", ""))


def is_correct(answer: str, facts: list[list[str]]) -> bool:
    """Every fact group must appear; a group is satisfied by any one of its alternatives."""
    text = normalize(answer)
    return all(any(normalize(alt) in text for alt in group) for group in facts)


def evaluate_answers(client: TestClient) -> dict:
    """Asks every golden question through /ask; scores what the API returns and, when the LLM
    answered, what the LLM said before the guardrail ("raw")."""
    final_ok = raw_ok = raw_verified = fallbacks = llm_answers = 0
    misses = []
    for case in GOLDEN:
        r = client.post("/ask", json={"question": case["question"]}).json()
        ok = is_correct(r["answer"], case["facts"])
        final_ok += ok
        if not ok:
            misses.append(f"{case['question']} -> {r['answer'][:90]}")
        rejected = r["rejected_llm_answer"]
        if r["engine"] == "qwen" or rejected:
            llm_answers += 1
            raw = rejected["answer"] if rejected else r["answer"]
            raw_ok += is_correct(raw, case["facts"])
            raw_verified += rejected is None
        fallbacks += r["engine"] == "extractive"
    n = len(GOLDEN)
    result = {"correct": final_ok / n, "fallback_rate": fallbacks / n, "misses": misses}
    if llm_answers:
        result |= {"llm_raw_correct": raw_ok / llm_answers, "llm_raw_verified": raw_verified / llm_answers}
    return result


def run(use_llm: bool) -> dict:
    if not use_llm:
        rag.OLLAMA_URL = "http://127.0.0.1:9"  # nothing listens: every answer is extractive
    app_module.CACHE_ENABLED = False  # measure fresh answers, not ones cached by an earlier run
    app_module.API_KEYS["eval"] = ["engineering"]  # the golden set covers engineering-only docs too
    with TestClient(app, headers={"X-API-Key": "eval"}) as client:
        results = {m: evaluate(client, m) for m in MODES}
        results["qwen+guardrail" if use_llm else "extractive"] = evaluate_answers(client)
    return results


def regressions(results: dict, baseline: dict) -> list[str]:
    return [f"{group}.{metric}: {results[group][metric]:.3f} < baseline {floor:.3f}"
            for group, metrics in baseline.items() if group in results
            for metric, floor in metrics.items() if results[group][metric] < floor - TOLERANCE]


def report(results: dict) -> None:
    print(f"{len(GOLDEN)} questions\n\n| search mode | recall@1 | recall@5 | MRR |\n|---|---|---|---|")
    for m in MODES:
        r = results[m]
        print(f"| {m} | {r['recall@1']:.2f} | {r['recall@5']:.2f} | {r['mrr']:.2f} |")
    print("\n| answers | correct | fallback rate | LLM raw correct | LLM raw verified |\n|---|---|---|---|---|")
    for engine in ("extractive", "qwen+guardrail"):
        if engine in results:
            r = results[engine]
            raw = lambda key: f"{r[key]:.2f}" if key in r else "-"
            print(f"| {engine} | {r['correct']:.2f} | {r['fallback_rate']:.2f} | {raw('llm_raw_correct')} | {raw('llm_raw_verified')} |")
    print("\n| stage | calls | p50 ms | p95 ms |\n|---|---|---|---|")
    for stage, samples in sorted(rag.SAMPLES.items()):
        p50, p95 = (rag.percentile(samples, q) * 1000 for q in (50, 95))
        print(f"| {stage} | {len(samples)} | {p50:.1f} | {p95:.1f} |")
    for engine in ("extractive", "qwen+guardrail"):
        for miss in results.get(engine, {}).get("misses", []):
            print(f"  miss ({engine}): {miss}")


if __name__ == "__main__":
    if "--multihop" in sys.argv and "--check" in sys.argv:
        sys.exit("--check gates golden.json only; eval_baseline.json has no multi-hop floors")
    results = run(use_llm="--llm" in sys.argv)
    report(results)
    if "--check" in sys.argv:
        failed = regressions(results, json.loads(BASELINE.read_text()))
        print("\nREGRESSION:\n  " + "\n  ".join(failed) if failed else "\nno regressions vs eval_baseline.json")
        sys.exit(1 if failed else 0)
