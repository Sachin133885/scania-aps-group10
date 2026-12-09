"""Streamlit dashboard for the Scania APS coursework project."""

import csv
from io import StringIO
import json
from pathlib import Path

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


def show_dashboard():
    st.set_page_config(page_title="Scania APS Inspection Priorities", layout="wide")
    st.caption("CSE431 MACHINE LEARNING · GROUP 10 · DAFFODIL INTERNATIONAL UNIVERSITY")
    st.title("Scania APS Inspection Priorities")
    st.write("Score truck fault records and prioritize them for air pressure system inspection.")
    model, nodes = load_model()
    cutoff = model["cutoff"]
    st.caption(f"Tuned Extra Trees · Validation-selected inspection cutoff {cutoff:.6f}")

    sample = (ROOT / "scania_demo.csv").read_bytes()
    source = st.radio("Input data", ["Run sample demo", "Upload a CSV"], horizontal=True)
    if source == "Run sample demo":
        records, scores = score_sample(sample)
    else:
        file = st.file_uploader("Upload a CSV with all 170 Scania features", type=["csv"])
        st.download_button("Download sample CSV", sample, file_name="scania_demo.csv", mime="text/csv")
        if file is None:
            return
        if file.size > 8 * 1024**2:
            st.error("Use a CSV smaller than 8 MB.")
            return
        try:
            records = read_records(file.getvalue(), model["features"])
            scores = score_records(records, model, nodes)
        except (UnicodeError, ValueError, csv.Error) as exc:
            st.error(f"Could not read the CSV. {exc}")
            return

    flagged = scores >= cutoff
    count_column, flag_column = st.columns(2)
    count_column.metric("Records scored", len(scores))
    flag_column.metric("Flagged for APS inspection", int(flagged.sum()))
    ranked = pd.DataFrame({
        "Record": np.arange(1, len(scores) + 1),
        "APS model score": scores,
        "Inspection status": np.where(flagged, "Flagged for inspection", "Below inspection cutoff"),
    }).sort_values("APS model score", ascending=False, kind="stable")
    st.subheader("Ranked inspection list")
    st.dataframe(ranked, hide_index=True, column_config={
        "APS model score": st.column_config.NumberColumn(format="%.6f")
    })
    st.download_button("Download ranked results", ranked.to_csv(index=False).encode(),
                       file_name="scania_inspection_results.csv", mime="text/csv")

    st.subheader("Inspect a record")
    record = st.selectbox("Record number", ranked["Record"].to_list())
    score = scores[record - 1]
    st.write(f"**APS model score** {score:.6f}")
    st.write("Flagged for inspection" if flagged[record - 1] else "Below inspection cutoff")
    indices = [model["features"].index(name) for name in model["top"]]
    scenarios = np.repeat(records[[record - 1]], len(indices), axis=0)
    medians = np.asarray(model["median"])
    scenarios[np.arange(len(indices)), indices] = medians[indices]
    deltas = score_records(scenarios, model, nodes) - score
    st.caption("Each row shows the score change after replacing one feature with its training median.")
    st.dataframe(pd.DataFrame({"Feature": model["top"], "Score change": deltas}),
                 hide_index=True, column_config={
                     "Score change": st.column_config.NumberColumn(format="%.4f")
                 })

    with st.expander("Official UCI benchmark · 16,000 records"):
        result = model["benchmark"]
        comparison = []
        for label, key in [("Saved cutoff", "saved"), ("0.50 cutoff", "default")]:
            row = result[key]
            comparison.append({
                "Decision rule": label, "APS recall": f'{row["tp"] / (row["tp"] + row["fn"]):.2%}',
                "Missed APS faults": row["fn"], "False positives": row["fp"],
                "Challenge cost points": row["cost"],
            })
        st.dataframe(pd.DataFrame(comparison), hide_index=True)
        st.caption("Each false positive costs 10 points and each missed fault costs 500. "
                   "An earlier draft examined the official benchmark labels.")
        st.markdown("[UCI APS Failure at Scania Trucks](https://doi.org/10.24432/C51S51)")


if __name__ == "__main__":
    show_dashboard()
