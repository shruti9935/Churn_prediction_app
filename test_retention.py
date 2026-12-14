"""
Tests for the AI retention assistant. The LLM is always mocked, so these run
offline and without a GEMINI_API_KEY.

Run:  python -m pytest test_retention.py -v
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import churn_core as core
import retention_assistant as ra

pipeline, schema, _ = core.load_artifacts()


@pytest.fixture(scope="module")
def explainer():
    return ra.Explainer(pipeline, schema, ra.load_background(schema))


@pytest.fixture(scope="module")
def scored():
    data = pd.read_csv("sample_customers.csv")
    X, _, _ = core.build_features(data, schema)
    _, probs = core.predict(pipeline, X, schema["threshold"])
    return data, X, probs


@pytest.fixture(scope="module")
def cases(scored, explainer):
    data, X, probs = scored
    return ra.build_cases(data, X, probs, explainer, schema, core.risk_band, top_n=5)


def good_reply(case, offer="SERVICE_RECOVERY_CALL"):
    return json.dumps({
        "reasons": [f"Their {case.drivers[0].feature} points to a risk of leaving."],
        "drivers_used": [case.drivers[0].feature],
        "offer_id": offer,
        "offer_rationale": "Addresses the top driver.",
        "email_subject": "We'd love to hear from you",
        "email_body": "Dear {name},\n\nThanks for banking with us.",
    })


# ---------------------------------------------------------------------------
# SHAP explanations
# ---------------------------------------------------------------------------
def test_background_is_real_training_rows():
    bg = ra.load_background(schema)
    assert len(bg) == 100 and list(bg.columns) == schema["features"]


def test_shap_values_add_up_to_the_prediction(scored, explainer):
    """SHAP's guarantee: base value + contributions = the model's probability."""
    _, X, probs = scored
    base, contribs = explainer.explain(X.iloc[:5])
    np.testing.assert_allclose(base + contribs.sum(axis=1).to_numpy(), probs[:5], atol=1e-6)


def test_cases_are_highest_risk_first(cases, scored):
    _, _, probs = scored
    ps = [c.probability for c in cases[0]]
    assert ps == sorted(ps, reverse=True)
    assert ps[0] == pytest.approx(float(np.max(probs)))


def test_drivers_skip_sensitive_features(cases):
    for case in cases[0]:
        assert case.drivers, "every case needs at least one driver"
        assert len(case.drivers) <= ra.TOP_K
        assert not {d.feature for d in case.drivers} & ra.SENSITIVE_FEATURES


def test_surname_is_never_sent_to_the_llm(cases):
    for case in cases[0]:
        assert case.name and case.name not in ra.build_prompt(case)


# ---------------------------------------------------------------------------
# Prompt grounding
# ---------------------------------------------------------------------------
def test_prompt_contains_top_drivers_and_catalog(cases):
    case = cases[0][0]
    prompt = ra.build_prompt(case)
    for d in case.drivers:
        assert d.describe() in prompt
    for oid in ra.OFFER_IDS:
        assert oid in prompt


def test_llm_receives_the_grounded_prompt(cases):
    case = cases[0][0]
    seen = {}

    def fake_llm(prompt):
        seen["prompt"] = prompt
        return good_reply(case)

    plan = ra.generate_plan(case, llm=fake_llm)
    assert seen["prompt"] == ra.build_prompt(case)
    assert plan["Source"] == "gemini" and plan["Note"] == ""


# ---------------------------------------------------------------------------
# Validation of the model's JSON
# ---------------------------------------------------------------------------
def test_valid_reply_is_used_and_name_filled_locally(cases):
    case = cases[0][0]
    plan = ra.generate_plan(case, llm=lambda p: good_reply(case))
    assert plan["Offer ID"] == "SERVICE_RECOVERY_CALL"
    assert plan["Email body"].startswith(f"Dear {case.name},")


def test_fenced_json_reply_is_accepted(cases):
    case = cases[0][0]
    plan = ra.generate_plan(case, llm=lambda p: "```json\n" + good_reply(case) + "\n```")
    assert plan["Source"] == "gemini"


def test_offer_outside_catalog_is_rejected(cases):
    case = cases[0][0]
    plan = ra.generate_plan(case, llm=lambda p: good_reply(case, offer="FREE_IPHONE"))
    assert plan["Source"] == "template"
    assert plan["Offer ID"] in ra.OFFER_CATALOG
    assert "rejected" in plan["Note"]


def test_reply_citing_unknown_driver_is_rejected(cases):
    case = cases[0][0]
    reply = json.loads(good_reply(case))
    reply["drivers_used"] = ["CreditHistory"]
    plan = ra.generate_plan(case, llm=lambda p: json.dumps(reply))
    assert plan["Source"] == "template" and "GroundingError" in plan["Note"]


@pytest.mark.parametrize("bad", ["not json", "{}", '{"reasons": []}'])
def test_malformed_reply_falls_back(cases, bad):
    plan = ra.generate_plan(cases[0][0], llm=lambda p: bad)
    assert plan["Source"] == "template"


def test_api_failure_falls_back(cases):
    def broken(prompt):
        raise ConnectionError("network down")

    plan = ra.generate_plan(cases[0][0], llm=broken)
    assert plan["Source"] == "template" and "ConnectionError" in plan["Note"]


# ---------------------------------------------------------------------------
# Template fallback (no API key)
# ---------------------------------------------------------------------------
def test_no_key_uses_template(cases, monkeypatch):
    monkeypatch.delenv(ra.KEY_ENV, raising=False)
    plan = ra.generate_plan(cases[0][0], key=ra.api_key())
    assert plan["Source"] == "template" and plan["Note"] == "no API key"


def test_template_offer_matches_top_driver(cases):
    for case in cases[0]:
        plan = ra.template_plan(case)
        assert plan.offer_id in ra.OFFER_CATALOG
        if case.risk != "Low":
            assert any(d.feature in ra.OFFER_CATALOG[plan.offer_id]["drivers"] for d in case.drivers) \
                or plan.offer_id == "SERVICE_RECOVERY_CALL"


def test_low_risk_gets_no_offer():
    case = ra.CustomerCase("1", "Lee", 0.1, "Low", [ra.Driver("Age", 30, 37, -2.0)])
    assert ra.template_plan(case).offer_id == "NO_ACTION"


def test_batch_plan_exports_to_csv(cases):
    plans = [ra.generate_plan(c) for c in cases[0]]
    csv = pd.DataFrame(plans).to_csv(index=False)
    back = pd.read_csv(pd.io.common.StringIO(csv))
    assert len(back) == len(cases[0])
    assert {"Customer", "Reasons", "Offer ID", "Email body", "Source"} <= set(back.columns)


def test_api_error_reason_is_shown_without_secrets():
    class FakeClientError(Exception):
        code, status = 403, "PERMISSION_DENIED"

    def failing_llm(prompt):
        raise FakeClientError("free tier not available, key=SECRET")

    case = ra.CustomerCase("c1", "Smith", 0.9, "High", [
        ra.Driver(feature="Tenure", value=0, typical=5, impact_pts=20.0)])
    plan = ra.generate_plan(case, llm=failing_llm)
    assert plan["Source"] == "template"
    assert "403 PERMISSION_DENIED" in plan["Note"]
    assert "SECRET" not in plan["Note"]


def test_features_at_their_typical_value_are_not_reasons():
    schema = {"defaults": {"Balance": 1000.0, "Tenure": 5.0, "Age": 37.0}}
    row = pd.Series({"Balance": 1000.0, "Tenure": 0.0, "Age": 60.0})
    contribs = pd.Series({"Balance": 0.30, "Tenure": 0.10, "Age": 0.05})
    drivers = ra.top_drivers(row, contribs, schema)
    assert [d.feature for d in drivers] == ["Tenure", "Age"]
