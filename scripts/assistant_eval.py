"""Evaluate the shopping assistant on the fixed benchmarks and write a report.

    QR_DEMO_DATA=~/.cache/quickrank/artifacts-v2 python scripts/assistant_eval.py --out docs/ASSISTANT_EVAL.md
    QR_LLM_PROVIDER=... QR_LLM_API_KEY=... python scripts/assistant_eval.py --planner llm   # needs a provider

Runs on the real release (simulated dark store), so latency and products are what the demo serves.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import quickrank.assistant as pkg  # noqa: E402
from quickrank.assistant.evaluation import run  # noqa: E402
from quickrank.storefront.shop import load_shop  # noqa: E402

# development sets were written or used while building the assistant; the blind sets were written by a separate
# agent from a one-page brief and committed unread. A blind set's first run is its generalisation measurement;
# after that it is used for fixes too, so its later scores are reported as development scores.
SETS = [("benchmark.json", "main", "dev"), ("benchmark_heldout.json", "held-out 1", "dev"),
        ("benchmark_heldout2.json", "held-out 2", "dev"), ("benchmark_dev_focus.json", "focus 1", "dev"),
        ("benchmark_dev_focus2.json", "focus 2", "dev"), ("benchmark_unseen.json", "blind 1", "blind, used"),
        ("benchmark_unseen2.json", "blind 2", "blind, used"), ("benchmark_final.json", "final blind", "blind, used"),
        ("benchmark_final2.json", "final blind 2", "blind, used"),
        ("benchmark_final3.json", "final blind 3", "blind, used"),
        ("benchmark_final4.json", "final blind 4", "blind, used"),
        ("benchmark_final5.json", "final blind 5", "blind, used")]
ROWS = [("conversations_fully_correct", "conversations fully correct"),
        ("request_understanding_rate", "requests understood (intent, constraints, right products)"),
        ("intent_accuracy", "intent accuracy"), ("constraint_accuracy", "constraint extraction"),
        ("wrong_product_turns", "turns showing a wrong product (type, veg or price)"),
        ("unsafe_cart_changes", "cart changed without a confirmation"),
        ("missed_confirmed_changes", "confirmations that changed nothing"),
        ("cart_state_errors", "cart contents wrong after a turn"),
        ("ungrounded_turns", "ungrounded replies (blocked)"), ("crashes", "crashes"),
        ("diet_violations", "turns breaking a dietary constraint"),
        ("quantity_or_size_errors", "turns with a wrong quantity or pack size"),
        ("grounded_rate", "grounded replies"), ("catalogue_faithful_rate", "products faithful to catalogue"),
        ("budget_respected_rate", "budget respected"), ("disclaims_unsupported_rate", "unsupported requests disclaimed"),
        ("tool_success_rate", "tool execution success"), ("latency_ms_p50", "latency p50 (ms)"),
        ("latency_ms_p95", "latency p95 (ms)"), ("tokens_total", "tokens"), ("cost_usd_total", "cost (USD)")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.getenv("QR_DEMO_DATA", str(Path.home() / ".cache/quickrank/artifacts-v2")))
    ap.add_argument("--release-name", help="label for the data in the report (default: folder name)")
    ap.add_argument("--planner", choices=["rules", "llm"], default="rules")
    ap.add_argument("--out")
    a = ap.parse_args()
    shop = load_shop(Path(a.data))
    factory = None
    if a.planner == "llm":
        from quickrank.assistant.llm import LLMPlanner, client_from_env
        from quickrank.assistant.planner import RulePlanner
        client = client_from_env()
        if client is None:
            print("QR_LLM_PROVIDER is not set: no LLM configured", file=sys.stderr)
            return 2
        factory = lambda sh: LLMPlanner(client, RulePlanner(sh.eng.qu, set(sh.type_key)))  # noqa: E731
    results = {}
    for name, _label, _kind in SETS:
        r = run(shop, factory, Path(pkg.__file__).with_name(name))
        results[name] = r
        print(name, json.dumps(r["summary"]))
    if a.out:
        out = Path(a.out)
        out.with_suffix(".json").write_text(json.dumps({k: {"summary": v["summary"], "conversations": v["conversations"],
                                                            "turns": v["turns"]} for k, v in results.items()},
                                                       indent=1, ensure_ascii=False))
        blind = json.loads((ROOT / "docs" / "ASSISTANT_BLIND_RUNS.json").read_text())
        f5, f4, f3, f2, f = blind["final5"], blind["final4"], blind["final3"], blind["final2"], blind["final"]
        k5 = f5["first_run"]["summary"]
        k5p, k5m = f5["same_set_same_scorer_on_previous_freeze"]["summary"], f5["same_set_same_scorer_on_main"]["summary"]
        h4, h4r = f4["first_run"]["summary"], f4["first_run_rescored"]["summary"]
        h4p = f4["same_set_corrected_scorer_on_previous_freeze"]["summary"]
        h4m = f4["same_set_corrected_scorer_on_main"]["summary"]
        g3, g3r = f3["first_run"]["summary"], f3["first_run_rescored"]["summary"]
        g3p = f3["same_set_corrected_scorer_on_previous_freeze"]["summary"]
        g3m = f3["same_set_corrected_scorer_on_main"]["summary"]
        g, gb = f2["first_run"]["summary"], f2["same_set_same_scorer_on_pr_head_before_this_phase"]["summary"]
        fr, fb = f["first_run"]["summary"], f["same_scorer_on_main_before_this_work"]["summary"]
        md = ["# Shopping assistant evaluation", "",
              f"Generated by `scripts/assistant_eval.py` on `{a.release_name or Path(a.data).name}` with the "
              f"`{a.planner}` planner. Per-turn details are in the JSON next to this file.", "",
              "## Generalisation: first run of final blind set 5 (the latest)", "",
              "Written by a separate agent from `docs/FINAL5_SET_BRIEF.md` and the catalogue facts alone (16 of 50 "
              "conversations on diet statements and conflicts), after the code was frozen at "
              f"`{f5['first_run']['code']}`; committed unread in `{f5['frozen_in']}` (sha256 `{f5['sha256'][:16]}…`) and "
              "run once. No scorer corrections were needed; earlier code is scored with the same scorer.", "",
              "| final blind set 5 (50 conversations, 180 turns) | `main` | previous freeze (`680981b`) "
              "| **first run (official)** |", "|---|---|---|---|"]
        for k, label in ROWS[:12]:
            md.append(f"| {label} | {k5m.get(k)} | {k5p.get(k)} | **{k5.get(k)}** |")
        md += ["", "## First run of final blind set 4", "",
              "Written by a separate agent from `docs/FINAL4_SET_BRIEF.md` and the catalogue facts alone, after the code was "
              f"frozen at `{f4['first_run']['code']}`; committed unread in `{f4['frozen_in']}` (sha256 `{f4['sha256'][:16]}…`) "
              "and run once. Bold is the official run. \"Rescored\" fixes one scorer inaccuracy found after the run (after "
              "an explicit lift, `veg: false` now matches \"no veg-only filter\"); the assistant's output is the same.", "",
              "| final blind set 4 (53 conversations, 180 turns) | `main` | previous freeze (`1719ae5`) "
              "| **first run (official)** | first run, rescored |", "|---|---|---|---|---|"]
        for k, label in ROWS[:12]:
            md.append(f"| {label} | {h4m.get(k)} | {h4p.get(k)} | **{h4.get(k)}** | {h4r.get(k)} |")
        md += ["", "## First run of final blind set 3", "",
               f"Committed unread in `{f3['frozen_in']}`, run once on `{f3['first_run']['code']}`:", "",
               "| final blind set 3 (52 conversations, 180 turns) | `main` | previous freeze (`9b6e04b`) "
               "| **first run** | first run, rescored |", "|---|---|---|---|---|"]
        for k, label in ROWS[:12]:
            md.append(f"| {label} | {g3m.get(k)} | {g3p.get(k)} | **{g3.get(k)}** | {g3r.get(k)} |")
        md += ["", "## First run of final blind set 2", "",
               f"Committed unread in `{f2['frozen_in']}` (sha256 `{f2['sha256'][:16]}…`), run once on "
               f"`{f2['first_run']['code']}`:", "",
               "| final blind set 2 (47 conversations, 148 turns) | before (`60a385c`) | **first run** |", "|---|---|---|"]
        for k, label in ROWS[:10]:
            md.append(f"| {label} | {gb.get(k)} | **{g.get(k)}** |")
        md += ["", "## First run of final blind set 1", "",
               f"Written the same way from `docs/FINAL_SET_BRIEF.md`; committed unread in `{f['frozen_in']}` "
               f"(sha256 `{f['sha256_prefix']}…`), run once on `{f['first_run']['code']}`:", "",
               "| final blind set (40 conversations, 117 turns) | main before (`b7bd140`) | **first run** |", "|---|---|---|"]
        for k, label in ROWS[:10]:
            md.append(f"| {label} | {fb.get(k)} | **{fr.get(k)}** |")
        md += ["", "Earlier blind sets, first runs (earlier scorer): blind 1, "
               f"{blind['unseen1']['first_run']['conversations_fully_correct']}; blind 2, "
               f"{blind['unseen2']['first_run']['conversations_fully_correct']} conversations fully correct.", "",
               "## Every set now", "",
               "All sets below have been used to find and fix bugs (the blind ones after their first run), so these are "
               "development scores, not generalisation estimates.", "",
               "| metric | " + " | ".join(lbl for _, lbl, _ in SETS) + " |", "|---|" + "---|" * len(SETS)]
        ss = [results[n]["summary"] for n, _, _ in SETS]
        md.append("| conversations / turns | " + " | ".join(f"{s['conversations']} / {s['turns']}" for s in ss) + " |")
        for k, label in ROWS:
            md.append(f"| {label} | " + " | ".join(str(s.get(k)) for s in ss) + " |")
        out.write_text("\n".join(md) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
