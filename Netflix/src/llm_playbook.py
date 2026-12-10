"""
src/llm_playbook.py

Builds an executive retention playbook and campaign copy from the aggregated
output of the deterministic retention engine (outputs/summary_metrics.json).

Flow:
    1. Load summary_metrics.json (the only input; raw user rows are never read).
    2. Ask a local Ollama model for a schema-constrained JSON playbook.
    3. Validate with pydantic, then cross-check every number in the text
       against the metrics file.
    4. Fall back to a deterministic template if Ollama is offline or returns
       something unusable.
    5. Write outputs/retention_playbook.json and print a terminal summary.

Requires: requests, pydantic>=2
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from pydantic import BaseModel, Field, ValidationError, ValidationInfo, field_validator

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METRICS = ROOT / "outputs" / "summary_metrics.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "retention_playbook.json"
OLLAMA_HOST = "http://localhost:11434"
DEFAULT_MODELS = ["llama3.2", "mistral"]

STATUS_VERIFIED = "VERIFIED"
STATUS_FALLBACK = "FALLBACK_USED"
STATUS_FLAGGED = "FLAGGED"


# --------------------------------------------------------------------------
# Output schema
# --------------------------------------------------------------------------

class ChurnDriver(BaseModel):
    rank: int = Field(ge=1, le=3)
    driver: str = Field(min_length=3)
    evidence: str = Field(min_length=10)
    recommended_focus: str = Field(min_length=10)


class FFMStrategy(BaseModel):
    target_segment: str = Field(min_length=3)
    rationale: str = Field(min_length=10)
    offer_design: str = Field(min_length=10)
    risks: str = Field(min_length=10)
    success_metrics: list[str] = Field(min_length=1)


class CampaignTemplate(BaseModel):
    action: str = Field(min_length=3)
    target_audience: str = Field(min_length=3)
    channel: str = Field(min_length=2)
    subject_line: str = Field(min_length=3)
    message_body: str = Field(min_length=20)
    call_to_action: str = Field(min_length=2)


class ExecutivePlaybook(BaseModel):
    executive_summary: str = Field(min_length=40)
    top_3_churn_drivers: list[ChurnDriver] = Field(min_length=3, max_length=3)
    ffm_downgrade_strategy: FFMStrategy
    automated_campaign_templates: list[CampaignTemplate] = Field(min_length=1)

    @field_validator("automated_campaign_templates")
    @classmethod
    def _cover_every_action(
        cls, templates: list[CampaignTemplate], info: ValidationInfo
    ) -> list[CampaignTemplate]:
        expected = (info.context or {}).get("actions")
        if not expected:
            return templates
        got = {t.action for t in templates}
        missing = sorted(set(expected) - got)
        unknown = sorted(got - set(expected))
        if missing or unknown:
            raise ValueError(
                f"campaign templates must cover exactly the engine actions; "
                f"missing={missing}, unknown={unknown}"
            )
        return templates


# --------------------------------------------------------------------------
# Metrics loading and numeric cross-checking
# --------------------------------------------------------------------------

def load_metrics(path: Path) -> dict[str, Any]:
    """Load the metrics file. The engine may write a bare object or a
    single-element list wrapping it, so both shapes are accepted."""
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, list):
        if not data or not isinstance(data[0], dict):
            raise ValueError("summary_metrics.json is an empty or malformed list")
        data = data[0]
    if not isinstance(data, dict) or "recommended_action_counts" not in data:
        raise ValueError("summary_metrics.json is missing 'recommended_action_counts'")
    return data


NUM_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s?([kKmM]\b|%)?")


def _parse_numbers(text: str) -> list[tuple[float, int, float]]:
    """Return (value, decimals, scale) for each numeric token in a string.
    scale is 1000 / 1_000_000 for K / M suffixes, otherwise 1."""
    found = []
    for raw, suffix in NUM_RE.findall(text):
        raw = raw.rstrip(",").replace(",", "")
        if not raw:
            continue
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        scale = {"k": 1e3, "m": 1e6}.get(suffix.lower(), 1) if suffix else 1
        found.append((float(raw), decimals, float(scale)))
    return found


def _walk(node: Any, sink: list[float]) -> None:
    if isinstance(node, bool):
        return
    if isinstance(node, (int, float)):
        sink.append(float(node))
    elif isinstance(node, str):
        sink.extend(v for v, _, _ in _parse_numbers(node))
    elif isinstance(node, dict):
        for k, v in node.items():
            _walk(k, sink)
            _walk(v, sink)
    elif isinstance(node, list):
        for item in node:
            _walk(item, sink)


def build_allowed_numbers(m: dict[str, Any]) -> list[float]:
    """Every number present in the metrics, plus a small set of simple
    derived values (shares of total users, fractions as percentages)."""
    allowed: list[float] = []
    _walk(m, allowed)

    # Fractions such as save_rate_assumption=0.25 are commonly quoted as 25%.
    allowed.extend(a * 100 for a in list(allowed) if 0 < a <= 1)

    overview = m.get("overview", {})
    total = overview.get("total_users")
    if total:
        for block in ("risk_tier_counts", "recommended_action_counts"):
            for count in m.get(block, {}).values():
                allowed.append(count / total * 100)
        tiers = m.get("risk_tier_counts", {})
        crit_high = tiers.get("Critical", 0) + tiers.get("High", 0)
        allowed.extend([crit_high, crit_high / total * 100])
    if "total_mrr" in overview and "mrr_at_risk" in overview:
        allowed.append(overview["total_mrr"] - overview["mrr_at_risk"])
    return allowed


def _supported(value: float, decimals: int, scale: float, allowed: list[float]) -> bool:
    scaled = value * scale
    tol = 0.5 * (10 ** -decimals) * scale + 1e-9
    return any(abs(scaled - a) <= tol for a in allowed)


def collect_strings(node: Any) -> list[str]:
    if isinstance(node, str):
        return [node]
    if isinstance(node, dict):
        return [s for v in node.values() for s in collect_strings(v)]
    if isinstance(node, list):
        return [s for v in node for s in collect_strings(v)]
    return []


def find_unverified_numbers(playbook: dict[str, Any], metrics: dict[str, Any]) -> list[str]:
    """Return numeric tokens in the generated prose that cannot be traced
    back to summary_metrics.json."""
    allowed = build_allowed_numbers(metrics)
    unverified: list[str] = []
    for text in collect_strings(playbook):
        for raw, suffix in NUM_RE.findall(text):
            clean = raw.rstrip(",").replace(",", "")
            if not clean:
                continue
            decimals = len(clean.split(".")[1]) if "." in clean else 0
            scale = {"k": 1e3, "m": 1e6}.get(suffix.lower(), 1) if suffix else 1
            value = float(clean)
            if scale == 1 and decimals == 0 and value in (1, 2, 3):
                continue  # "top 3", "1st", and similar ordinal wording
            if not _supported(value, decimals, float(scale), allowed):
                token = f"{raw.rstrip(',')}{suffix}"
                if token not in unverified:
                    unverified.append(token)
    return unverified


# --------------------------------------------------------------------------
# Prompting and Ollama client
# --------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a senior retention strategist for a streaming service. You are "
    "given aggregated churn metrics as JSON. Produce an executive retention "
    "playbook that matches the requested JSON schema.\n"
    "Hard rules:\n"
    "- Use ONLY numbers that appear in the provided metrics. Never invent "
    "figures, discounts, prices, percentages, or timeframes.\n"
    "- Quote numbers exactly as given (rounding to the same or fewer decimals "
    "is fine).\n"
    "- Provide exactly one campaign template per recommended action, and copy "
    "each action name verbatim into the 'action' field, including "
    "'Targeted Retention Outreach'. For 'No Intervention (Monitor)' write a "
    "monitoring note instead of a customer promotion.\n"
    "- top_3_churn_drivers must be ranked 1 to 3 and grounded in "
    "top_cohort_insights and the churn_by_* tables.\n"
    "- Keep campaign copy free of numeric offers; use {first_name} as the "
    "only placeholder.\n"
    "- Respond with JSON only."
)


def build_messages(metrics: dict[str, Any], retry_error: str | None = None) -> list[dict[str, str]]:
    payload = json.dumps(metrics, separators=(",", ":"))
    actions = list(metrics["recommended_action_counts"].keys())
    user = (
        f"Metrics:\n{payload}\n\n"
        f"Required campaign actions (one template each): {json.dumps(actions)}"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
    if retry_error:
        messages.append({
            "role": "user",
            "content": f"Your previous answer was rejected: {retry_error}. "
                       "Return corrected JSON only.",
        })
    return messages


class OllamaUnavailable(Exception):
    pass


def call_ollama(host: str, model: str, messages: list[dict[str, str]], timeout: int) -> str:
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "format": ExecutivePlaybook.model_json_schema(),
        "options": {"temperature": 0.1},
    }
    try:
        resp = requests.post(f"{host}/api/chat", json=body, timeout=timeout)
    except requests.exceptions.RequestException as exc:
        raise OllamaUnavailable(f"cannot reach Ollama at {host}: {exc.__class__.__name__}") from exc
    if resp.status_code == 404:
        raise OllamaUnavailable(f"model '{model}' is not pulled locally")
    if resp.status_code != 200:
        raise OllamaUnavailable(f"Ollama returned HTTP {resp.status_code}")
    try:
        return resp.json()["message"]["content"]
    except (ValueError, KeyError) as exc:
        raise OllamaUnavailable("unexpected Ollama response shape") from exc


def generate_with_llm(
    metrics: dict[str, Any], host: str, models: list[str], timeout: int, attempts: int = 2
) -> tuple[ExecutivePlaybook, str]:
    """Try each candidate model; on schema failure retry once with feedback.
    Raises OllamaUnavailable if nothing usable comes back."""
    context = {"actions": list(metrics["recommended_action_counts"].keys())}
    last_error = "no model attempted"

    for model in models:
        retry_error: str | None = None
        for _ in range(attempts):
            try:
                raw = call_ollama(host, model, build_messages(metrics, retry_error), timeout)
            except OllamaUnavailable as exc:
                last_error = str(exc)
                if "cannot reach" in last_error:
                    raise  # server is down; trying other models is pointless
                break  # try the next model
            try:
                playbook = ExecutivePlaybook.model_validate_json(raw, context=context)
                return playbook, model
            except ValidationError as exc:
                errs = "; ".join(
                    f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:5]
                )
                retry_error = errs
                last_error = f"{model} failed schema validation: {errs}"
    raise OllamaUnavailable(last_error)


# --------------------------------------------------------------------------
# Deterministic fallback
# --------------------------------------------------------------------------

CAMPAIGN_LIBRARY: dict[str, dict[str, str]] = {
    "No Intervention (Monitor)": {
        "target_audience": "Low-risk subscribers with healthy recent activity",
        "channel": "None (internal monitoring)",
        "subject_line": "No outbound message",
        "message_body": "No customer-facing message. Keep these accounts in the weekly "
                        "risk-score refresh and escalate only if their tier changes.",
        "call_to_action": "Monitor",
    },
    "Automated Genre Re-Engagement Push": {
        "target_audience": "Medium-risk subscribers whose activity has slipped",
        "channel": "Push notification and email",
        "subject_line": "New picks in your favorite genre",
        "message_body": "Hi {first_name}, we added fresh titles in the genre you watch "
                        "most. Pick up where you left off with a recommendation list "
                        "built around your taste.",
        "call_to_action": "See my picks",
    },
    "Auto-Pay Incentive + 15-Day Grace Lock": {
        "target_audience": "Subscribers with payment-related churn risk",
        "channel": "Email and in-app banner",
        "subject_line": "Keep your plan running without interruption",
        "message_body": "Hi {first_name}, switch to auto-pay and your account stays "
                        "protected by a grace period if a payment ever fails. "
                        "It takes under a minute to set up.",
        "call_to_action": "Turn on auto-pay",
    },
    "Tier Downgrade Offer (to Basic or FFM Ad-Supported)": {
        "target_audience": "Price-sensitive, high-risk subscribers on higher-cost plans",
        "channel": "Email and in-app offer",
        "subject_line": "A lighter plan that still fits you",
        "message_body": "Hi {first_name}, if your viewing has changed, you can move to a "
                        "lower-cost plan instead of leaving. Keep your profiles and "
                        "watch history and change plans again whenever you like.",
        "call_to_action": "Compare plans",
    },
    "Targeted Retention Outreach": {
        "target_audience": "Critical-risk subscribers with the highest revenue exposure",
        "channel": "Personal email and retention-team call",
        "subject_line": "We would like to hear from you",
        "message_body": "Hi {first_name}, we noticed you have not been around lately and "
                        "want to make sure the service works for you. A member of our "
                        "team can help with any issue or find a plan that suits you better.",
        "call_to_action": "Talk to our team",
    },
    "Multi-Profile Family Share Prompt": {
        "target_audience": "Single-profile subscribers who could share the account",
        "channel": "In-app prompt and email",
        "subject_line": "Make it a shared watchlist",
        "message_body": "Hi {first_name}, add a profile for someone at home so everyone "
                        "gets their own recommendations and watch history under one plan.",
        "call_to_action": "Add a profile",
    },
}


def _generic_template(action: str) -> dict[str, str]:
    return {
        "target_audience": f"Subscribers flagged for '{action}'",
        "channel": "Email",
        "subject_line": "A note about your subscription",
        "message_body": "Hi {first_name}, we would like to help you get more from your "
                        "subscription. Take a look at what is available for your account.",
        "call_to_action": "Review my account",
    }


def build_fallback(metrics: dict[str, Any]) -> ExecutivePlaybook:
    o = metrics.get("overview", {})
    actions = metrics["recommended_action_counts"]
    cohorts = metrics.get("top_cohort_insights", [])[:3]

    summary = (
        f"Of {o.get('total_users'):,} subscribers, {o.get('churned_users'):,} have churned, "
        f"an overall churn rate of {o.get('overall_churn_rate_pct')}%. "
        f"Monthly recurring revenue at risk is {o.get('mrr_at_risk'):,} "
        f"({o.get('mrr_at_risk_pct')}% of {o.get('total_mrr'):,} total MRR). "
        f"Assuming a {round(o.get('save_rate_assumption', 0) * 100)}% save rate, targeted "
        f"interventions would protect about {o.get('projected_mrr_saved'):,} in MRR."
    )

    drivers = []
    for i, c in enumerate(cohorts, start=1):
        drivers.append(ChurnDriver(
            rank=i,
            driver=c["cohort"].replace("_", " ").replace("=", ": "),
            evidence=(
                f"{c['users']:,} users churn at {c['churn_rate_pct']}%, a lift of "
                f"{c['lift_vs_overall']} versus the overall rate, with {c['excess_churners']} "
                f"excess churners and {c['mrr_at_risk']:,} MRR at risk."
            ),
            recommended_focus=(
                f"Prioritise this cohort in the {c['cohort'].split('=')[0].replace('_', ' ')} "
                f"retention workflow and track its churn rate weekly."
            ),
        ))
    while len(drivers) < 3:  # only reachable if the engine emitted fewer than 3 cohorts
        n = len(drivers) + 1
        drivers.append(ChurnDriver(
            rank=n, driver="Insufficient cohort data",
            evidence="The metrics file contains fewer than three ranked cohorts.",
            recommended_focus="Re-run the retention engine to populate more cohort insights.",
        ))

    basic = next((g for g in metrics.get("churn_by_subscription_type", [])
                  if g["group"] == "Basic"), None)
    downgrade_key = next((a for a in actions if a.startswith("Tier Downgrade")), None)
    downgrade_n = actions.get(downgrade_key) if downgrade_key else None
    basic_txt = (
        f"Basic subscribers churn at {basic['churn_rate_pct']}% across {basic['users']:,} users. "
        if basic else ""
    )
    ffm = FFMStrategy(
        target_segment="High-risk subscribers on higher-priced plans who show declining activity"
                       + (f" ({downgrade_n} users currently routed to the downgrade offer)."
                          if downgrade_n is not None else "."),
        rationale=(
            basic_txt +
            "Offering a lower-cost or ad-supported tier keeps price-sensitive users "
            "inside the revenue base instead of losing them entirely."
        ),
        offer_design="Present Basic or FFM Ad-Supported as an opt-in alternative at the "
                     "moment of cancellation intent, preserving profiles and watch history.",
        risks="Downgrades lower average revenue per user and can cannibalise subscribers "
              "who would have stayed on their current plan.",
        success_metrics=[
            "Downgrade acceptance rate among offered users",
            "Three-month retention of downgraded users versus a holdout group",
            "Net MRR retained after accounting for downgrade revenue loss",
        ],
    )

    templates = []
    for action in actions:
        base = CAMPAIGN_LIBRARY.get(action) or _generic_template(action)
        templates.append(CampaignTemplate(action=action, **base))

    return ExecutivePlaybook(
        executive_summary=summary,
        top_3_churn_drivers=drivers,
        ffm_downgrade_strategy=ffm,
        automated_campaign_templates=templates,
    )


# --------------------------------------------------------------------------
# Orchestration and output
# --------------------------------------------------------------------------

def run(args: argparse.Namespace) -> int:
    metrics_path = Path(args.metrics)
    try:
        metrics = load_metrics(metrics_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"[error] could not load metrics from {metrics_path}: {exc}", file=sys.stderr)
        return 1

    models = [args.model] if args.model else DEFAULT_MODELS
    status = STATUS_VERIFIED
    source = "template"
    notes: list[str] = []
    unverified: list[str] = []

    try:
        playbook, used_model = generate_with_llm(metrics, args.host, models, args.timeout)
        source = f"ollama:{used_model}"
        unverified = find_unverified_numbers(playbook.model_dump(), metrics)
        if unverified:
            status = STATUS_FLAGGED
            notes.append(f"{len(unverified)} numeric claim(s) not traceable to summary_metrics.json")
            if args.strict:
                playbook = build_fallback(metrics)
                status, source = STATUS_FALLBACK, "template"
                notes.append("strict mode: LLM output replaced by deterministic template")
    except OllamaUnavailable as exc:
        playbook = build_fallback(metrics)
        status = STATUS_FALLBACK
        notes.append(f"LLM unavailable or invalid: {exc}")

    # The fallback is generated from the metrics directly, but it is checked too
    # so a template edit that introduces a stray number is caught immediately.
    if source == "template":
        template_issues = find_unverified_numbers(playbook.model_dump(), metrics)
        if template_issues:
            unverified = template_issues
            notes.append("template contains untraceable numbers; review CAMPAIGN_LIBRARY")

    result = {
        "validation_status": status,
        "source": source,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics_file": str(metrics_path),
        "unverified_numbers": unverified,
        "notes": notes,
        "playbook": playbook.model_dump(),
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print_summary(result, out_path)
    return 0


def print_summary(result: dict[str, Any], out_path: Path) -> None:
    pb = result["playbook"]
    line = "=" * 72
    print(f"\n{line}\nEXECUTIVE RETENTION PLAYBOOK\n{line}")
    print(f"Status : {result['validation_status']}")
    print(f"Source : {result['source']}")
    for note in result["notes"]:
        print(f"Note   : {note}")
    if result["unverified_numbers"]:
        print(f"Check  : unverified numbers -> {', '.join(result['unverified_numbers'])}")

    print(f"\nSUMMARY\n{pb['executive_summary']}")

    print("\nTOP 3 CHURN DRIVERS")
    for d in sorted(pb["top_3_churn_drivers"], key=lambda x: x["rank"]):
        print(f"  {d['rank']}. {d['driver']}\n     {d['evidence']}")

    ffm = pb["ffm_downgrade_strategy"]
    print(f"\nFFM / DOWNGRADE STRATEGY\n  Target : {ffm['target_segment']}\n"
          f"  Offer  : {ffm['offer_design']}")

    print("\nCAMPAIGN TEMPLATES")
    for t in pb["automated_campaign_templates"]:
        print(f"  - {t['action']}\n      [{t['channel']}] {t['subject_line']}")

    print(f"\nSaved to {out_path}\n{line}\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate an LLM-assisted retention playbook.")
    p.add_argument("--metrics", default=str(DEFAULT_METRICS), help="path to summary_metrics.json")
    p.add_argument("--output", default=str(DEFAULT_OUTPUT), help="path for retention_playbook.json")
    p.add_argument("--model", default=None, help="Ollama model (default: llama3.2, then mistral)")
    p.add_argument("--host", default=OLLAMA_HOST, help="Ollama base URL")
    p.add_argument("--timeout", type=int, default=120, help="request timeout in seconds")
    p.add_argument("--strict", action="store_true",
                   help="replace LLM output with the template if any number fails verification")
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(run(parse_args()))
