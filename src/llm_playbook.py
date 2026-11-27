"""Executive retention playbook generator.

The model only ever sees outputs/summary_metrics.json (never raw subscriber rows).
Local Ollama is tried first; if it is unreachable, or if --strict is set and the
answer cites a number that is not in the summary, a deterministic template is used.
"""
import argparse
import json
import re
import sys
from pathlib import Path
from typing import List

import requests
from pydantic import BaseModel, Field, ValidationError

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODELS = ["llama3.2", "mistral"]
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


class ChurnDriver(BaseModel):
    driver: str
    evidence: str
    recommended_action: str


class ExecutivePlaybook(BaseModel):
    executive_summary: str
    top_3_churn_drivers: List[ChurnDriver] = Field(min_length=3, max_length=3)
    ffm_downgrade_strategy: str
    campaign_template: str


def _numbers_in(text):
    return [t.rstrip(",") for t in NUM_RE.findall(text)]


def collect_allowed(obj, acc=None):
    """Every number present in the summary, from numeric values and from strings."""
    acc = set() if acc is None else acc
    if isinstance(obj, dict):
        for k, v in obj.items():
            collect_allowed(k, acc)
            collect_allowed(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            collect_allowed(v, acc)
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)):
        acc.add(float(obj))
    elif isinstance(obj, str):
        acc.update(float(t.replace(",", "")) for t in _numbers_in(obj))
    return acc


def find_unverified_numbers(text, summary):
    """Return numbers in `text` that cannot be traced to the summary.

    A cited figure matches if it equals a summary value at the precision it was
    written with, after allowing for scale (fractions vs percents, $27.9K vs 27907.47).
    """
    allowed = collect_allowed(summary)
    bad = []
    for tok in _numbers_in(text):
        value = float(tok.replace(",", ""))
        decimals = len(tok.split(".")[1]) if "." in tok else 0
        tol = 0.5 * 10 ** -decimals + 1e-9
        ok = any(abs(value - a * s) <= tol * max(s, 1) for a in allowed for s in (1, 100, 0.01, 0.001, 0.000001))
        if not ok:
            bad.append(tok)
    return bad


def _flatten(playbook):
    return json.dumps(playbook.model_dump())


def fallback_playbook(summary):
    m = summary["meta"]
    cliff = next(b for b in summary["inactivity"] if b["bucket"] == "30d+")
    tier = summary["top_segments"]["subscription_type"][0]
    pay = summary["top_segments"]["payment_method"][0]
    acts = {a["action"]: a for a in summary["actions"]}
    down = next(v for k, v in acts.items() if k.startswith("Tier Downgrade"))
    save_pct = int(round(m["save_rate_assumption"] * 100))
    return ExecutivePlaybook(
        executive_summary=(
            f"{m['churn_pct']}% of subscribers have churned ({m['churned_users']:,} of {m['users']:,}). "
            f"{m['at_risk_users']:,} active-risk users carry ${m['mrr_at_risk']:,.2f} of monthly recurring revenue "
            f"({m['mrr_at_risk_pct']}% of ${m['total_mrr']:,.2f}). At a {save_pct}% save rate, targeted actions "
            f"protect ${m['projected_mrr_saved']:,.2f} per month."),
        top_3_churn_drivers=[
            ChurnDriver(
                driver="Inactivity beyond 30 days",
                evidence=(f"{cliff['users']:,} users inactive {cliff['bucket']} churn at {cliff['churn_pct']}% "
                          f"({cliff['lift']}x lift, {cliff['excess_churners']} excess churners, "
                          f"${cliff['mrr_at_risk']:,.2f} MRR at risk)."),
                recommended_action="Trigger the automated genre re-engagement push at 21+ inactive days."),
            ChurnDriver(
                driver=f"{tier['value']} tier price sensitivity",
                evidence=f"{tier['value']} users churn at {tier['churn_pct']}% ({tier['lift']}x lift).",
                recommended_action="Offer a lower-cost path before cancellation instead of a blanket discount."),
            ChurnDriver(
                driver=f"{pay['value']} payment friction",
                evidence=(f"{pay['value']} payers churn at {pay['churn_pct']}% ({pay['lift']}x lift, "
                          f"${pay['mrr_at_risk']:,.2f} MRR at risk)."),
                recommended_action="Push an auto-pay incentive with a 15-day grace lock."),
        ],
        ffm_downgrade_strategy=(
            f"Route low-engagement Standard and Premium users to a Basic or FFM ad-supported tier: "
            f"{down['users']:,} at-risk users (${down['mrr_at_risk']:,.2f} MRR at risk) receive this offer after "
            f"payment-friction users are handled first."),
        campaign_template=(
            "Subject: We saved your spot\n"
            "Hi {first_name}, it has been a while since you watched {favorite_genre}. Pick up where you left off, "
            "or switch to a plan that fits how you watch. If a payment slips, you keep access during a 15-day grace window."),
    )


def call_ollama(summary, model):
    schema = ExecutivePlaybook.model_json_schema()
    system = ("You are a retention analyst. Use ONLY numbers that appear in the provided JSON. "
              "Do not estimate, round differently, or invent figures. Reply with JSON matching the schema.")
    payload = {"model": model, "stream": False, "format": schema,
               "options": {"temperature": 0.1},
               "messages": [{"role": "system", "content": system},
                            {"role": "user", "content": json.dumps(summary)}]}
    r = requests.post(OLLAMA_URL, json=payload, timeout=180)
    r.raise_for_status()
    return ExecutivePlaybook.model_validate_json(r.json()["message"]["content"])


def generate(summary, models, strict):
    for model in models:
        try:
            pb = call_ollama(summary, model)
        except (requests.RequestException, ValidationError, KeyError, ValueError) as exc:
            print(f"[llm] {model} unavailable or invalid: {type(exc).__name__}", file=sys.stderr)
            continue
        bad = find_unverified_numbers(_flatten(pb), summary)
        if bad and strict:
            print(f"[llm] {model} cited unverified numbers {bad}; reverting to template", file=sys.stderr)
            break
        return pb, f"ollama:{model}", bad
    pb = fallback_playbook(summary)
    return pb, "deterministic_fallback", find_unverified_numbers(_flatten(pb), summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", default="outputs/summary_metrics.json")
    ap.add_argument("--out", default="outputs/retention_playbook.json")
    ap.add_argument("--model", nargs="*", default=DEFAULT_MODELS)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    pb, source, bad = generate(summary, args.model, args.strict)
    doc = {"data": {"source": source,
                    "validation_status": "passed" if not bad else "flagged",
                    "unverified_numbers": bad,
                    "playbook": pb.model_dump()}}
    Path(args.out).write_text(json.dumps(doc, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote {args.out} | source={source} | unverified={len(bad)}")


if __name__ == "__main__":
    main()
