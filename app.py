"""Streamlit dashboard for the Scania APS coursework project."""

import csv
from io import StringIO
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    model = json.loads((ROOT / "model.json").read_text(encoding="utf-8"))
    dtype = np.dtype([
        ("left", "<i4"), ("right", "<i4"), ("feature", "<i4"),
        ("split", "<f8"), ("probability", "<f8"),
    ])
    nodes = np.fromfile(ROOT / "model.bin", dtype=dtype)
    return model, nodes


def read_records(payload, features):
    reader = csv.reader(StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
    header = [name.strip() for name in next(reader, [])]
    if len(header) != len(set(header)):
        raise ValueError("The CSV contains duplicate column names.")
    missing = [name for name in features if name not in header]
    if missing:
        raise ValueError(f"Missing {len(missing)} model columns, including {', '.join(missing[:4])}.")
    indices = [header.index(name) for name in features]
    records = []
    for row in reader:
        if not row:
            continue
        if len(row) != len(header):
            raise ValueError(f"Record {len(records) + 1} has the wrong number of fields.")
        records.append([row[index].strip() for index in indices])
        if len(records) > 2000:
            raise ValueError("Use up to 2,000 records per batch.")
    if not records:
        raise ValueError("The CSV has no records to score.")
    raw = pd.DataFrame(records, columns=features)
    clean = raw.replace(r"(?i)^(?:na|nan|n/a|null|none)?$", np.nan, regex=True)
    numeric = clean.apply(pd.to_numeric, errors="coerce")
    invalid = (numeric.isna() & clean.notna()).to_numpy() | np.isinf(numeric.to_numpy())
    if invalid.any():
        i, j = np.argwhere(invalid)[0]
        raise ValueError(f"Record {i + 1} has a non-numeric value in {features[j]}.")
    return numeric.to_numpy(dtype=float)


def score_records(records, model, nodes):
    filled = np.where(np.isnan(records), model["median"], records)
    logged = np.sign(filled) * np.log1p(np.abs(filled))
    values = ((logged - model["mean"]) / model["scale"]).astype(np.float32)
    totals = np.zeros(len(records))
    row_indices = np.arange(len(records))
    for root in model["offsets"]:
        positions = np.full(len(records), root, dtype=np.intp)
        active = row_indices
        while active.size:
            current = nodes[positions[active]]
            is_leaf = current["left"] == -1
            totals[active[is_leaf]] += current["probability"][is_leaf]
            active = active[~is_leaf]
            branches = current[~is_leaf]
            go_left = values[active, branches["feature"]] <= branches["split"]
            positions[active] = root + np.where(go_left, branches["left"], branches["right"])
    return totals / len(model["offsets"])


@st.cache_data(max_entries=1)
def score_sample(payload):
    model, nodes = load_model()
    data = read_records(payload, model["features"])
    return data, score_records(data, model, nodes)

STYLE = """
<style>
.stApp { background: #f2f6fa; color: #15283e; }
.stApp > header { background: #f2f6fa; }
.block-container { max-width: 1240px; padding-top: 2.5rem; padding-bottom: 3rem; }
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stLayoutWrapper"] {
    min-width: 0;
}
.aps-hero {
    border-radius: 20px;
    padding: clamp(1.3rem, 4vw, 2.8rem);
    background: linear-gradient(120deg, #112641 18%, #17455e 72%, #195669);
    color: #f7fcff;
    margin-bottom: 0.45rem;
}
.aps-hero .aps-course {
    margin: 0 0 0.65rem;
    color: #a8e1e4;
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 0.055em;
}
.aps-hero h1 {
    margin: 0;
    padding: 0;
    color: white;
    line-height: 1.09;
    font-size: clamp(1.95rem, 5vw, 3.25rem);
    letter-spacing: -0.04em;
}
.aps-hero .aps-subtitle { margin: 0.75rem 0 0; color: #e2eef5; max-width: 43rem; }
.aps-hero .aps-method { margin: 1.35rem 0 0; color: #c6dee9; font-size: .88rem; }
.aps-hero .aps-method strong { color: #ffffff; }
[data-testid="stMetric"] {
    background: #fff;
    border: 1px solid #dbe5ed;
    border-radius: 14px;
    padding: 0.8rem 1rem;
    height: 100%;
}
[data-testid="stMetricLabel"] p { color: #38526b; font-weight: 600; }
[data-testid="stMetricValue"] { color: #142f47; font-weight: 720; }
[data-testid="stRadio"] label p { font-weight: 600; }
.aps-record {
    padding: 0.7rem 0.85rem;
    margin-bottom: 0.5rem;
    border-radius: 8px;
    background: #ebf1f6;
    color: #24445f;
    font-weight: 650;
}
.aps-record.flagged { background: #fff0cf; color: #593a00; }
</style>
"""


def show_dashboard():
    st.set_page_config(page_title="Scania APS Inspection Priorities", layout="wide")
    model, nodes = load_model()
    cutoff = model["cutoff"]
    st.html(STYLE)
    st.html(f"""
        <section class="aps-hero" aria-labelledby="aps-page-title">
            <p class="aps-course">CSE431 MACHINE LEARNING · GROUP 10 · DIU</p>
            <h1 id="aps-page-title">Scania APS Inspection Priorities</h1>
            <p class="aps-subtitle">Rank truck fault records and identify which ones to inspect
                first for an air pressure system (APS) fault.</p>
            <p class="aps-method">Tuned Extra Trees &nbsp;·&nbsp;
                Validation-selected cutoff <strong>{cutoff:.6f}</strong></p>
        </section>
    """)

    sample = (ROOT / "scania_demo.csv").read_bytes()
    inspection, benchmark = st.tabs(["Inspection workspace", "Model benchmark"])
    with inspection:
        with st.container(border=True):
            st.subheader("Choose records")
            source = st.radio("Input data", ["Run sample demo", "Upload a CSV"],
                              horizontal=True, label_visibility="collapsed")
            if source == "Run sample demo":
                st.caption("The sample contains 100 Scania records. Flags indicate inspection priority.")
                records, scores = score_sample(sample)
            else:
                records, scores = upload_records(sample, model, nodes)
        if records is not None:
            show_inspections(records, scores, model, nodes)
    with benchmark:
        show_benchmark(model)


def upload_records(sample, model, nodes):
    st.caption("Use a UTF-8 CSV with all 170 Scania features. Maximum 2,000 records and 8 MB.")
    st.download_button("Download sample CSV", sample, file_name="scania_demo.csv", mime="text/csv")
    file = st.file_uploader("Upload Scania records", type=["csv"], max_upload_size=8)
    if file is None:
        return None, None
    if file.size > 8 * 1024**2:
        st.error("Use a CSV smaller than 8 MB.")
        return None, None
    try:
        records = read_records(file.getvalue(), model["features"])
        return records, score_records(records, model, nodes)
    except (UnicodeError, ValueError, csv.Error) as exc:
        st.error(f"Could not read the CSV. {exc}")
        return None, None


def show_inspections(records, scores, model, nodes):
    flagged = scores >= model["cutoff"]
    flagged_count = int(flagged.sum())
    scored_col, flagged_col, below_col = st.columns(3)
    scored_col.metric("Records scored", f"{len(scores):,}")
    flagged_col.metric("Flagged for APS inspection", f"{flagged_count:,}")
    below_col.metric("Below inspection cutoff", f"{len(scores) - flagged_count:,}")

    ranked = pd.DataFrame({
        "Record": np.arange(1, len(scores) + 1),
        "APS model score": scores,
        "Inspection status": np.where(flagged, "Flagged for inspection", "Below inspection cutoff"),
    }).sort_values("APS model score", ascending=False, kind="stable")
    with st.container(border=True):
        st.subheader("Ranked inspection list")
        flagged_only = st.toggle("Show flagged records only")
        visible_rows = ranked[ranked["Inspection status"] == "Flagged for inspection"] if flagged_only else ranked
        if visible_rows.empty:
            st.info("No records reached the inspection cutoff.")
        else:
            st.dataframe(visible_rows, hide_index=True, width="stretch", height=340,
                         column_config={"APS model score": st.column_config.NumberColumn(format="%.6f")})
        st.download_button("Download full ranked CSV", ranked.to_csv(index=False).encode(),
                           file_name="scania_inspection_results.csv", mime="text/csv")

    with st.container(border=True):
        st.subheader("Inspect a record")
        detail, explanation = st.columns([1, 2], gap="large")
        with detail:
            record = st.selectbox("Record number", ranked["Record"].to_list())
            score = scores[record - 1]
            st.metric("APS model score", f"{score:.6f}")
            if flagged[record - 1]:
                st.html('<p class="aps-record flagged">Flagged for inspection</p>')
            else:
                st.html('<p class="aps-record">Below inspection cutoff</p>')
        with explanation:
            st.markdown("**How individual features affect this score**")
            st.caption("Each bar shows the score change after replacing one feature with its training median.")
            indices = [model["features"].index(name) for name in model["top"]]
            scenarios = np.repeat(records[[record - 1]], len(indices), axis=0)
            scenarios[np.arange(len(indices)), indices] = np.asarray(model["median"])[indices]
            changes = score_records(scenarios, model, nodes) - score
            draw_score_changes(model["top"], changes)


def draw_score_changes(features, changes):
    values = pd.DataFrame({"Feature": features, "Score change": changes})
    values["Direction"] = np.where(changes >= 0, "Increased", "Decreased")
    chart = alt.Chart(values).mark_bar(cornerRadius=3, size=16).encode(
        y=alt.Y("Feature:N", sort=features, title=None),
        x=alt.X("Score change:Q", title="Change in model score", axis=alt.Axis(format=".2f")),
        color=alt.Color("Direction:N", scale=alt.Scale(
            domain=["Increased", "Decreased"], range=["#ba651e", "#167378"]
        ), legend=None),
        tooltip=["Feature:N", alt.Tooltip("Score change:Q", format="+.4f")],
    ).properties(height=160)
    st.altair_chart(chart, width="stretch")
    with st.expander("Exact score changes"):
        st.dataframe(values[["Feature", "Score change"]], hide_index=True, width="stretch",
                     column_config={"Score change": st.column_config.NumberColumn(format="%.4f")})


def show_benchmark(model):
    result = model["benchmark"]
    saved, default = result["saved"], result["default"]
    st.subheader("Official UCI benchmark")
    st.caption("16,000 records · The inspection cutoff was chosen on validation data.")
    detected_col, recall_col, cost_col = st.columns(3)
    detected_col.metric("APS faults detected", f'{saved["tp"]} of {saved["tp"] + saved["fn"]}')
    recall_col.metric("APS recall", f'{saved["tp"] / (saved["tp"] + saved["fn"]):.2%}')
    cost_col.metric("Challenge cost points", f'{saved["cost"]:,}')
    st.markdown("**How the inspection cutoff changes results**")
    rows = []
    for label, values in [("Validation-selected cutoff", saved), ("0.50 cutoff", default)]:
        rows.append({
            "Decision rule": label, "APS faults detected": values["tp"], "Missed APS faults": values["fn"],
            "False positives": values["fp"], "Challenge cost points": values["cost"],
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("An unnecessary inspection costs 10 challenge points. A missed APS fault costs 500. "
               "An earlier project draft examined the official benchmark labels.")
    st.markdown("[UCI APS Failure at Scania Trucks](https://doi.org/10.24432/C51S51)")


if __name__ == "__main__":
    show_dashboard()
