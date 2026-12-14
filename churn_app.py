"""
Customer Churn Prediction -- Streamlit app.

Run with:  streamlit run churn_app.py
Train first with:  python train_model.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

import churn_core as core
import retention_assistant as ra

st.set_page_config(page_title="Churn Prediction App", layout="centered")
st.markdown(
    "<h1 style='text-align:center;color:teal;'>Customer Churn Prediction</h1>",
    unsafe_allow_html=True,
)


@st.cache_resource
def _load():
    return core.load_artifacts()


try:
    pipeline, schema, metrics = _load()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

THRESHOLD = schema.get("threshold", 0.5)
FEATURES = schema["features"]

st.caption(
    f"Model: **{schema.get('model', 'unknown')}** · trained on "
    f"{schema.get('trained_rows', 0):,} customers · decision threshold "
    f"{THRESHOLD:.2f}"
)

batch_tab, single_tab, retain_tab, about_tab = st.tabs(
    ["Batch prediction", "Single customer", "Retention assistant", "Model performance"]
)


# --------------------------------------------------------------------------
# Batch prediction from an uploaded CSV
# --------------------------------------------------------------------------
def render_batch():
    """Batch scoring. Returns early on bad input (st.stop() would blank the other tabs)."""
    st.write("Upload customer data to score every row.")
    st.caption("Expected columns: " + ", ".join(FEATURES))

    uploaded = st.file_uploader("CSV file", type=["csv"])

    if uploaded is None:
        st.info("Upload a CSV to continue, or use the **Single customer** tab.")
        st.session_state.pop("batch", None)  # don't plan for a file that was removed
        return
    try:
        data = pd.read_csv(uploaded, encoding="utf-8-sig")
    except Exception as exc:
        st.error(f"Could not read that CSV: {exc}")
        return

    if data.empty:
        st.error("That file has no rows.")
        return

    st.write("Uploaded data preview:")
    st.dataframe(data.head())

    X, missing, mapping = core.build_features(data, schema)

    # Warn *before* showing any numbers, so nobody reads a prediction
    # built on defaults without knowing it.
    if missing:
        st.warning(
            "These columns were not found and were filled with training "
            "defaults, so the predictions below are less reliable: "
            + ", ".join(missing)
        )
    renamed = {t: s for t, s in mapping.items() if t != s}
    if renamed:
        st.caption(
            "Matched columns: "
            + ", ".join(f"`{s}` -> `{t}`" for t, s in renamed.items())
        )
    if len(missing) == len(FEATURES):
        st.error("None of the expected columns were found. Nothing to predict on.")
        return

    try:
        preds, probs = core.predict(pipeline, X, THRESHOLD)
    except Exception as exc:
        st.error(f"Prediction failed: {type(exc).__name__}: {exc}")
        return

    results = data.copy()
    results["Churn Prediction"] = preds
    results["Churn Probability (%)"] = (probs * 100).round(2)
    results["Risk"] = [core.risk_band(p) for p in probs]

    st.session_state["batch"] = (data, X, probs)
    st.success(f"Scored {len(results):,} customers.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted to churn", f"{int(preds.sum()):,}")
    c2.metric("Churn rate", f"{preds.mean():.1%}")
    c3.metric("Avg probability", f"{probs.mean() * 100:.1f}%")

    display = ["Churn Prediction", "Churn Probability (%)", "Risk"]
    for ident in ("CustomerId", "Surname"):
        if ident in results.columns:
            display.insert(0, ident)
    st.dataframe(results[display])

    st.download_button(
        "Download predictions as CSV",
        results.to_csv(index=False).encode("utf-8"),
        file_name="churn_predictions.csv",
        mime="text/csv",
    )

    # ---- Insights -----------------------------------------------------
    if "Gender" not in missing:
        st.markdown("### Churn rate by gender")
        by_gender = (
            pd.DataFrame({"Gender": X["Gender"], "Churn": preds})
            .dropna(subset=["Gender"])
            .groupby("Gender", as_index=False)["Churn"]
            .mean()
        )
        if not by_gender.empty:
            fig, ax = plt.subplots()
            sns.barplot(data=by_gender, x="Gender", y="Churn", ax=ax)
            ax.set_ylabel("Churn rate")
            ax.set_ylim(0, 1)
            st.pyplot(fig)
            plt.close(fig)

    if "Balance" not in missing:
        st.markdown("### Churn rate by balance tier")
        tiers = pd.DataFrame(
            {"Tier": core.balance_tier(X["Balance"]), "Churn": preds}
        ).dropna(subset=["Tier"])
        by_tier = tiers.groupby("Tier", as_index=False, observed=True)["Churn"].mean()
        if not by_tier.empty:
            fig, ax = plt.subplots()
            sns.barplot(data=by_tier, x="Tier", y="Churn", ax=ax)
            ax.set_ylabel("Churn rate")
            ax.set_ylim(0, 1)
            st.pyplot(fig)
            plt.close(fig)


with batch_tab:
    render_batch()


# --------------------------------------------------------------------------
# Single-customer prediction
# --------------------------------------------------------------------------
with single_tab:
    st.write("Enter one customer's details.")
    values = {}
    columns = st.columns(2)

    for i, feature in enumerate(FEATURES):
        target = columns[i % 2]
        default = schema["defaults"][feature]
        if feature in schema["categorical"]:
            options = schema["categories"].get(feature, [])
            index = options.index(default) if default in options else 0
            values[feature] = target.selectbox(feature, options, index=index)
        else:
            low, high = schema["ranges"].get(feature, [0.0, float(default) * 4 + 1])
            # Counts, flags and scores (Tenure, NumOfProducts, IsActiveMember,
            # Satisfaction Score...) are whole numbers: step by 1, never 0.1.
            whole = all(float(v).is_integer() for v in (low, high, default))
            if whole:
                values[feature] = target.number_input(
                    feature,
                    min_value=int(low),
                    max_value=int(high),
                    value=int(default),
                    step=1,
                )
            else:
                values[feature] = target.number_input(
                    feature,
                    min_value=float(low),
                    max_value=float(high),
                    value=float(default),
                    step=1.0 if float(high - low) > 20 else 0.1,
                )

    if st.button("Predict churn risk", type="primary"):
        X_one = pd.DataFrame([values])[FEATURES]
        preds, probs = core.predict(pipeline, X_one, THRESHOLD)
        prob = float(probs[0])
        band = core.risk_band(prob)
        st.session_state["single"] = (X_one, prob)

        st.metric("Churn probability", f"{prob * 100:.1f}%")
        st.progress(min(max(prob, 0.0), 1.0))
        message = f"**{band} risk** — predicted to {'churn' if preds[0] else 'stay'}."
        (st.error if band == "High" else st.warning if band == "Medium" else st.success)(
            message
        )


# --------------------------------------------------------------------------
# AI retention assistant: SHAP drivers -> reasons, catalog offer, email
# --------------------------------------------------------------------------
@st.cache_resource
def _explainer():
    return ra.Explainer(pipeline, schema, ra.load_background(schema))


def _secrets():
    try:
        return st.secrets
    except Exception:
        return None


def _driver_chart(contribs: pd.Series):
    """Horizontal bars: which features pushed this customer's risk up or down."""
    pts = (contribs * 100).sort_values()
    fig, ax = plt.subplots(figsize=(6, 0.45 * len(pts) + 0.8))
    ax.barh(pts.index, pts.values, color=["#2a9d8f" if v < 0 else "#e76f51" for v in pts])
    ax.axvline(0, color="#444", linewidth=0.8)
    ax.set_xlabel("Effect on churn probability (percentage points)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


with retain_tab:
    st.write(
        "Explains why each high-risk customer is likely to leave (SHAP), then "
        "drafts the reasons, a retention offer from a fixed catalog and an email."
    )
    key = ra.api_key(_secrets())
    if key:
        st.success("Gemini key found: plans are written by the LLM and validated (any that fail fall back to the template, with the reason shown).")
    else:
        st.info(
            f"Template mode: set `{ra.KEY_ENV}` (env or `.streamlit/secrets.toml`) "
            "for LLM-written plans. Reasons and offers below still come from SHAP."
        )

    sources = []
    if "batch" in st.session_state:
        sources.append("Uploaded batch")
    if "single" in st.session_state:
        sources.append("Last single customer")

    if not sources:
        st.info("Score a CSV in **Batch prediction** or a customer in **Single customer** first.")
    else:
        source = st.radio("Customers", sources, horizontal=True)
        if source == "Uploaded batch":
            data, X, probs = st.session_state["batch"]
            top_n = st.slider("Plan for the top N highest-risk customers", 1, min(25, len(X)), min(5, len(X)))
        else:
            X, prob = st.session_state["single"]
            data, probs, top_n = X, [prob], 1

        if st.button("Generate retention plans", type="primary"):
            with st.spinner("Explaining predictions and drafting plans..."):
                cases, contribs = ra.build_cases(
                    data, X, probs, _explainer(), schema, core.risk_band, top_n=top_n
                )
                plans = [ra.generate_plan(c, key=key) for c in cases]
            st.session_state["plans"] = (plans, contribs)

        if "plans" in st.session_state:
            plans, contribs = st.session_state["plans"]
            failed = [p["Note"] for p in plans if p["Source"] == "template" and p["Note"]]
            if failed:
                st.warning(
                    f"{len(failed)} of {len(plans)} plans used the template instead of "
                    f"Gemini: {failed[0]}"
                )
            for plan, (_, row) in zip(plans, contribs.iterrows()):
                title = (
                    f"{plan['Customer']} · {plan['Risk']} risk "
                    f"({plan['Churn Probability (%)']:.1f}%) · {plan['Offer']}"
                )
                with st.expander(title):
                    _driver_chart(row)
                    st.markdown("**Why they may leave**")
                    for reason in plan["Reasons"].split(" | "):
                        st.markdown(f"- {reason}")
                    st.markdown(f"**Offer:** {plan['Offer']} — {plan['Offer rationale']}")
                    st.markdown(f"**Email:** {plan['Email subject']}")
                    st.text(plan["Email body"])
                    st.caption(f"Source: {plan['Source']}" + (f" · {plan['Note']}" if plan["Note"] else ""))

            st.download_button(
                "Download retention plan as CSV",
                pd.DataFrame(plans).to_csv(index=False).encode("utf-8"),
                file_name="retention_plan.csv",
                mime="text/csv",
            )

    with st.expander("Offer catalog"):
        st.caption("The assistant can only choose from these offers. Edit OFFER_CATALOG in retention_assistant.py.")
        st.dataframe(
            pd.DataFrame(ra.OFFER_CATALOG).T[["name", "description", "drivers"]]
        )


# --------------------------------------------------------------------------
# Real, measured model performance
# --------------------------------------------------------------------------
with about_tab:
    st.markdown("### Model comparison")
    if metrics:
        st.caption(
            "Measured on the held-out 20% test split by `train_model.py` — "
            "not hard-coded."
        )
        st.dataframe(pd.DataFrame(metrics).T)
    else:
        st.info("Run `python train_model.py` to generate model_metrics.json.")

    st.markdown("### Excluded columns")
    st.caption(
        "`Complain` is recorded after a customer churns (r=0.996 with the "
        "target) and would inflate accuracy to ~99.8% while being useless in "
        "production. `CustomerId`, `RowNumber` and `Surname` are identifiers. "
        "All are deliberately excluded from the feature set."
    )
