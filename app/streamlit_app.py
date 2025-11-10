import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

# Optional export helpers (CSV/PDF/ZIP)
try:
    from app.utils_export import dataframe_to_csv_bytes, make_zip_bytes, build_pdf_summary, PDF_ENABLED, summary_filename  # type: ignore
except Exception:
    try:
        from utils_export import dataframe_to_csv_bytes, make_zip_bytes, build_pdf_summary, PDF_ENABLED, summary_filename  # type: ignore
    except Exception:
        dataframe_to_csv_bytes = None  # type: ignore
        make_zip_bytes = None  # type: ignore
        build_pdf_summary = None  # type: ignore
        PDF_ENABLED = False  # type: ignore
        summary_filename = lambda: "summary.txt"  # type: ignore

try:
    import joblib
except Exception:  # pragma: no cover
    joblib = None


ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "ph_ndhs2022_childmarriage_18_24.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
PREPROCESS_PATH = ARTIFACTS_DIR / "preprocess.pkl"
THRESHOLDS_PATH = ROOT / "config" / "thresholds.json"
REGION_LABELS_PATH = ROOT / "config" / "region_labels.json"
PARQUET_PATH = ROOT / "data" / "cohort.parquet"


def load_thresholds() -> dict:
    default_cfg = {"bands": {"high": {"min": 0.30}, "medium": {"min": 0.15, "max": 0.29}, "low": {"max": 0.1499}}}
    try:
        with open(THRESHOLDS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default_cfg


def compute_label(series_v511: pd.Series) -> pd.Series:
    # child_marriage = 1 if v511 < 18 else 0; never married assumed 0 in 18–24 cohort
    def _lab(val):
        try:
            if pd.isna(val):
                return 0
            return 1 if float(val) < 18 else 0
        except Exception:
            return 0
    return series_v511.apply(_lab).astype(int)


def band_from_prob(p: float, high_min: float, med_min: float, med_max: float, low_max: float) -> str:
    if p >= high_min:
        return "High"
    if med_min <= p <= med_max:
        return "Medium"
    if p < low_max:
        return "Low"
    # Fallback for edge cases
    if p < med_min:
        return "Low"
    return "Medium"


def get_label_maps(df: pd.DataFrame) -> dict:
    # Default label dictionaries (DHS-style)
    edu_labels = {0: "No education", 1: "Primary", 2: "Secondary", 3: "Higher"}
    wealth_labels = {1: "Poorest", 2: "Poorer", 3: "Middle", 4: "Richer", 5: "Richest"}
    residence_labels = {1: "Urban", 2: "Rural"}
    # Region labels: try config file; otherwise build Region {code}
    region_labels: dict[int, str] = {}
    try:
        with open(REGION_LABELS_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
            region_labels = {int(k): str(v) for k, v in raw.items()}
    except Exception:
        pass
    if not region_labels:
        for code in sorted(pd.Series(df["v024"]).dropna().unique().tolist()):
            try:
                region_labels[int(code)] = f"Region {int(code)}"
            except Exception:
                region_labels[str(code)] = f"Region {code}"

    return {
        "v106": edu_labels,
        "v190": wealth_labels,
        "v025": residence_labels,
        "v024": region_labels,
    }


def compute_metrics_at_threshold(df_in: pd.DataFrame, threshold: float) -> dict:
    y_true = df_in["child_marriage"].astype(int).values
    y_prob = df_in["pred_prob"].astype(float).values
    y_pred = (y_prob >= float(threshold)).astype(int)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    total = max(1, tn + fp + fn + tp)
    acc = (tn + tp) / total
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec) / max(1e-12, (prec + rec))
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def reset_filter_state():
    for key in ("filter_regions", "filter_wealth", "filter_residence"):
        if key in st.session_state:
            del st.session_state[key]
    st.experimental_rerun()


def extract_logistic_odds(model_obj) -> pd.DataFrame | None:
    try:
        base = getattr(model_obj, "base_estimator", None)
        if base is None:
            return None
        prep = base.named_steps.get("prep")
        clf = base.named_steps.get("clf")
        cat_names = list(prep.named_transformers_["cat"].get_feature_names_out(["v106", "v190", "v025", "v024"]))
        feature_names = cat_names + ["v012"]
        coefs = clf.coef_.ravel()
        or_df = pd.DataFrame({"feature": feature_names, "coef": coefs, "odds_ratio": np.exp(coefs)})
        return or_df.sort_values("coef", key=lambda s: s.abs(), ascending=False).head(20)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_dataset(csv_path: Path, parquet_path: Path) -> pd.DataFrame:
    use_columns = [
        "v012",
        "v511",
        "v106",
        "v190",
        "v025",
        "v024",
        "v005",
        "v021",
    ]
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)

    df = pd.read_csv(csv_path, usecols=use_columns, low_memory=False)
    try:
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(parquet_path, index=False)
    except Exception:
        pass
    return df


st.set_page_config(page_title="Child Marriage Risk (18–24)", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --cm-primary: #1f4172;
        --cm-accent: #ff914d;
        --cm-muted: #f5f7fb;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .cm-metric-card {
        background: white;
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 10px 30px rgba(31, 65, 114, 0.08);
        border: 1px solid rgba(31, 65, 114, 0.08);
    }
    .cm-section-title {
        font-weight: 600 !important;
        color: var(--cm-primary) !important;
    }
    div[data-testid="stMetricValue"] {
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Child Marriage Risk (18–24)")

st.caption(
    "This prototype displays only aggregate statistics. Row-level exports are disabled."
)

# Metadata banner if available
meta_path = ARTIFACTS_DIR / "model_metadata.json"
if meta_path.exists():
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        st.info(f"Model: {meta.get('model','?')} • Generated: {meta.get('generated_at','?')} • Seed: {meta.get('seed','?')}")
    except Exception:
        pass

# Sidebar configuration
cfg = load_thresholds()
with st.sidebar:
    st.header("Risk band thresholds")
    high_min = st.number_input("High risk ≥", min_value=0.0, max_value=1.0, value=float(cfg["bands"]["high"]["min"]), step=0.01, key="display_high")
    med_min = st.number_input("Medium min", min_value=0.0, max_value=1.0, value=float(cfg["bands"]["medium"]["min"]), step=0.01, key="display_med_min")
    med_max = st.number_input("Medium max", min_value=0.0, max_value=1.0, value=float(cfg["bands"]["medium"]["max"]), step=0.01, key="display_med_max")
    low_max = st.number_input("Low <", min_value=0.0, max_value=1.0, value=float(cfg["bands"]["low"]["max"]), step=0.01, key="display_low")
    st.caption("Adjust thresholds to stress-test band definitions. Save them below to persist across sessions.")

    with st.expander("Persist thresholds to config", expanded=False):
        with st.form("threshold_persist_form"):
            new_high = st.number_input("High risk ≥ " , min_value=0.0, max_value=1.0, value=float(high_min), step=0.01, key="persist_high")
            new_med_min = st.number_input("Medium min ", min_value=0.0, max_value=1.0, value=float(med_min), step=0.01, key="persist_med_min")
            new_med_max = st.number_input("Medium max ", min_value=0.0, max_value=1.0, value=float(med_max), step=0.01, key="persist_med_max")
            new_low = st.number_input("Low < ", min_value=0.0, max_value=1.0, value=float(low_max), step=0.01, key="persist_low")
            submitted_thresholds = st.form_submit_button("Save thresholds.json")
            if submitted_thresholds:
                try:
                    new_cfg = {"bands": {"high": {"min": new_high}, "medium": {"min": new_med_min, "max": new_med_max}, "low": {"max": new_low}}}
                    THRESHOLDS_PATH.write_text(json.dumps(new_cfg, indent=2), encoding="utf-8")
                    st.success("Thresholds saved. Reload the app to apply globally.")
                except Exception as e:
                    st.error(f"Failed to save thresholds: {e}")

    st.markdown("---")

# Load data
try:
    df = load_dataset(CSV_PATH, PARQUET_PATH)
except FileNotFoundError:
    st.error(f"CSV not found at {CSV_PATH}")
    st.stop()
except Exception as e:
    st.error(f"Failed to load dataset: {e}")
    st.stop()

# Basic governance columns check
required_cols = ["v012", "v511", "v106", "v190", "v025", "v024", "v005", "v021"]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    st.error(f"Missing required columns: {missing}")
    st.stop()

# Cohort and weights
df = df[(df["v012"] >= 18) & (df["v012"] <= 24)].copy()
df["w"] = df["v005"].astype(float) / 1e6
df["child_marriage"] = compute_label(df["v511"])  # for prevalence reporting

# Load artifacts
model = None
preprocess = None
if joblib is None:
    st.warning("joblib not available; predictions disabled.")
else:
    if MODEL_PATH.exists():
        try:
            model = joblib.load(MODEL_PATH)
        except Exception as e:
            st.warning(f"Could not load model: {e}")
    # Preprocess artifact is optional for external use; model already encapsulates preprocessing
    if PREPROCESS_PATH.exists():
        try:
            preprocess = joblib.load(PREPROCESS_PATH)
        except Exception:
            preprocess = None

pred_probs = None
if model is not None:
    feature_cols = ["v012", "v106", "v190", "v025", "v024"]
    X = df[feature_cols].copy()
    try:
        # Calibrated model wraps a pipeline that includes preprocessing
        pred_probs = model.predict_proba(X)[:, 1]
    except Exception as e:
        st.warning(f"Prediction pipeline failed: {e}")

if pred_probs is not None:
    df["pred_prob"] = pred_probs
    df["risk_band"] = [band_from_prob(p, high_min, med_min, med_max, low_max) for p in pred_probs]
    st.success("Model artifacts loaded. Predictions computed for filtered cohort.")
else:
    st.info("Model artifacts not available yet. Metrics below are observed labels only.")

# Audience filters
st.markdown("<h3 class='cm-section-title'>Audience filters</h3>", unsafe_allow_html=True)
filter_cols = st.columns((1, 1, 1, 0.6), gap="medium")
all_regions = sorted(df["v024"].dropna().unique().tolist())
all_wealth = sorted(df["v190"].dropna().unique().tolist())
all_residence = sorted(df["v025"].dropna().unique().tolist())
with filter_cols[0]:
    sel_regions = st.multiselect("Region (v024)", options=all_regions, default=all_regions, key="filter_regions")
with filter_cols[1]:
    sel_wealth = st.multiselect("Wealth (v190)", options=all_wealth, default=all_wealth, key="filter_wealth")
with filter_cols[2]:
    sel_urban = st.multiselect("Residence (v025)", options=all_residence, default=all_residence, key="filter_residence")
with filter_cols[3]:
    st.button("Reset filters", on_click=reset_filter_state)

mask = df["v024"].isin(sel_regions) & df["v190"].isin(sel_wealth) & df["v025"].isin(sel_urban)
dfv = df.loc[mask].copy()

share_table = None
if "risk_band" in dfv.columns and dfv["w"].sum() > 0:
    share_table = (
        dfv.groupby("risk_band")["w"].sum() / dfv["w"].sum()
    ).reindex(["High", "Medium", "Low"]).fillna(0.0)

summary_tab, evaluation_tab, whatif_tab, downloads_tab, figures_tab = st.tabs([
    "Summary",
    "Evaluation",
    "What-if Explorer",
    "Downloads",
    "Figures",
])

with summary_tab:
    st.markdown("<h4 class='cm-section-title'>Snapshot</h4>", unsafe_allow_html=True)
    metrics_cols = st.columns(3)
    with metrics_cols[0]:
        if dfv["w"].sum() > 0:
            prev = float((dfv["child_marriage"] * dfv["w"]).sum() / dfv["w"].sum())
        else:
            prev = 0.0
        st.metric("Weighted prevalence (observed)", f"{prev:.2%}")
    if share_table is not None:
        with metrics_cols[1]:
            st.metric("High risk share", f"{share_table.get('High', 0.0):.2%}")
        with metrics_cols[2]:
            st.metric("Medium risk share", f"{share_table.get('Medium', 0.0):.2%}")

        share_df = share_table.reset_index()
        share_df.columns = ["risk_band", "weighted_share"]
        chart = (
            alt.Chart(share_df)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(
                x=alt.X("risk_band", title="Risk band"),
                y=alt.Y("weighted_share", title="Weighted share", axis=alt.Axis(format="%")),
                color=alt.Color("risk_band", scale=alt.Scale(range=["#c62828", "#fb8c00", "#2e7d32"]), legend=None),
                tooltip=["risk_band", alt.Tooltip("weighted_share", format=".2%")],
            )
            .properties(height=280)
        )
        st.altair_chart(chart, use_container_width=True)

    if "risk_band" in dfv.columns:
        st.markdown("<h4 class='cm-section-title'>Band shares by region</h4>", unsafe_allow_html=True)
        by_region = (
            dfv.pivot_table(index="v024", columns="risk_band", values="w", aggfunc="sum", fill_value=0.0)
            .div(dfv.groupby("v024")["w"].sum(), axis=0)
            .reindex(columns=["High", "Medium", "Low"]).fillna(0.0)
        )
        st.dataframe((by_region * 100).round(2), use_container_width=True)
    else:
        st.info("Risk band outputs appear after saving model artifacts.")

with evaluation_tab:
    if "pred_prob" in df.columns:
        st.markdown("<h4 class='cm-section-title'>Threshold evaluation</h4>", unsafe_allow_html=True)
        scope = st.radio("Metric scope", ["Filtered cohort", "Full cohort"], horizontal=True)
        eval_df = dfv if scope == "Filtered cohort" else df
        thr_eval = st.slider("Classification threshold", 0.0, 1.0, float(med_min), 0.01)
        metrics = compute_metrics_at_threshold(eval_df, thr_eval)
        kpi_cols = st.columns(4)
        kpi_cols[0].metric("Accuracy", f"{metrics['accuracy']:.3f}")
        kpi_cols[1].metric("Precision", f"{metrics['precision']:.3f}")
        kpi_cols[2].metric("Recall", f"{metrics['recall']:.3f}")
        kpi_cols[3].metric("F1", f"{metrics['f1']:.3f}")
        st.markdown("<h5 style='margin-top:1.2rem;' class='cm-section-title'>Confusion matrix</h5>", unsafe_allow_html=True)
        cm = pd.DataFrame(
            [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]],
            index=["Actual 0", "Actual 1"],
            columns=["Pred 0", "Pred 1"],
        )
        st.dataframe(cm, use_container_width=True)

        or_df = extract_logistic_odds(model)
        with st.expander("Top logistic coefficients (odds ratios)"):
            if or_df is not None:
                st.dataframe(or_df.rename(columns={"coef": "Coef", "odds_ratio": "OR"}), use_container_width=True)
                st.caption("OR > 1 increases risk; OR < 1 decreases risk. Features are one-hot for categorical variables.")
            else:
                st.caption("Coefficients unavailable (model not logistic baseline with accessible coefficients).")
    else:
        st.info("Model artifacts not available yet. Run the training notebook to enable evaluation.")

with whatif_tab:
    if model is not None:
        st.markdown("<h4 class='cm-section-title'>Scenario explorer</h4>", unsafe_allow_html=True)
        label_maps = get_label_maps(df)
        inv_maps = {k: {v_label: v_code for v_code, v_label in v_map.items()} for k, v_map in label_maps.items()}
        with st.form("what_if_form"):
            c1, c2 = st.columns(2)
            c3, c4 = st.columns(2)
            age_val = int(np.clip(np.nanmedian(df["v012"].astype(float)), 18, 24)) if len(df) else 20
            v012_in = c1.number_input("Age (v012)", min_value=18, max_value=24, value=age_val, step=1, help="Age in years (18–24)")
            v106_labels = [label_maps["v106"].get(int(x), str(x)) for x in sorted(pd.Series(df["v106"]).dropna().unique().tolist())]
            v106_label = c2.selectbox("Education (v106)", options=v106_labels, help="DHS v106: Education level")
            v190_labels = [label_maps["v190"].get(int(x), str(x)) for x in sorted(pd.Series(df["v190"]).dropna().unique().tolist())]
            v190_label = c3.selectbox("Wealth (v190)", options=v190_labels, help="DHS v190: Wealth quintile")
            v025_labels = [label_maps["v025"].get(int(x), str(x)) for x in sorted(pd.Series(df["v025"]).dropna().unique().tolist())]
            v025_label = c4.selectbox("Residence (v025)", options=v025_labels, help="DHS v025: Urban/Rural")
            v024_labels = [label_maps["v024"].get(int(x), f"Region {x}") for x in sorted(pd.Series(df["v024"]).dropna().unique().tolist())]
            v024_label = st.selectbox("Region (v024)", options=v024_labels, help="PSA region names")
            submitted = st.form_submit_button("Predict")
        if submitted:
            v106_code = inv_maps["v106"].get(v106_label, v106_label)
            v190_code = inv_maps["v190"].get(v190_label, v190_label)
            v025_code = inv_maps["v025"].get(v025_label, v025_label)
            v024_code = None
            for code, name in label_maps["v024"].items():
                if name == v024_label:
                    v024_code = code
                    break
            if v024_code is None:
                v024_code = v024_label

            sample = pd.DataFrame([
                {"v012": v012_in, "v106": v106_code, "v190": v190_code, "v025": v025_code, "v024": v024_code}
            ])
            try:
                p = float(model.predict_proba(sample)[:, 1][0])
                band = band_from_prob(p, high_min, med_min, med_max, low_max)
                st.metric("Predicted probability of marriage <18", f"{p:.2%}")
                if band == "High":
                    st.error(
                        f"Risk band: High — ≥ {high_min:.0%}. Recommended: reinforce schooling retention, targeted social protection, and SRH services."
                    )
                elif band == "Medium":
                    st.warning(
                        f"Risk band: Medium — between {med_min:.0%} and {med_max:.0%}. Suggested: monitor and support at community level; prioritize education and SRH access."
                    )
                else:
                    st.info(
                        f"Risk band: Low — < {low_max:.0%}. Maintain universal services; continue monitoring."
                    )

                st.caption("Inputs used:")
                st.write(
                    f"Age: {v012_in} • Education: {v106_label} • Wealth: {v190_label} • Residence: {v025_label} • Region: {v024_label}"
                )

                hist = st.session_state.get("history", [])
                hist.append(
                    {
                        "timestamp": pd.Timestamp.utcnow().isoformat(),
                        "v012": v012_in,
                        "v106_label": v106_label,
                        "v190_label": v190_label,
                        "v025_label": v025_label,
                        "v024_label": v024_label,
                        "pred_prob": p,
                        "band": band,
                        "thresholds": {"high": high_min, "med_min": med_min, "med_max": med_max, "low": low_max},
                    }
                )
                st.session_state["history"] = hist
            except Exception as e:
                st.warning(f"What-if prediction failed: {e}")

        st.markdown("<h5 class='cm-section-title'>Recent scenarios</h5>", unsafe_allow_html=True)
        hist = st.session_state.get("history", [])
        if hist:
            hdf = pd.DataFrame(hist)
            st.dataframe(hdf, use_container_width=True, height=250)
            export_cols = st.columns(2)
            if dataframe_to_csv_bytes is not None:
                with export_cols[0]:
                    st.download_button(
                        "Download scenarios (CSV)", data=dataframe_to_csv_bytes(hdf), file_name="what_if_history.csv"
                    )
            if build_pdf_summary is not None:
                with export_cols[1]:
                    metrics_json = None
                    mpath = ARTIFACTS_DIR / "metrics.json"
                    if mpath.exists():
                        try:
                            metrics_json = json.loads(mpath.read_text(encoding="utf-8"))
                        except Exception:
                            metrics_json = None
                    pdf_bytes = build_pdf_summary(hdf, cfg, metrics_json)
                    st.download_button(
                        "Download summary" + (" (PDF)" if PDF_ENABLED else " (TXT)"),
                        data=pdf_bytes,
                        file_name=summary_filename(),
                    )
        else:
            st.caption("No scenarios logged yet.")
    else:
        st.caption("Load model artifacts by running the notebook to enable what-if predictions.")

with downloads_tab:
    st.markdown("<h4 class='cm-section-title'>Reports & downloads</h4>", unsafe_allow_html=True)
    rep_csv = ARTIFACTS_DIR / "report.csv"
    slice_files = [ARTIFACTS_DIR / f"slice_metrics_{k}.csv" for k in ["v024", "v190", "v025"]]
    cols_down = st.columns(3)
    if rep_csv.exists() and dataframe_to_csv_bytes is not None:
        rep_df = pd.read_csv(rep_csv)
        with cols_down[0]:
            st.download_button("Download report.csv", data=dataframe_to_csv_bytes(rep_df), file_name="report.csv")
    else:
        st.caption("report.csv not found; run the notebook.")
    if any(p.exists() for p in slice_files) and make_zip_bytes is not None:
        with cols_down[1]:
            zip_bytes = make_zip_bytes([p for p in slice_files if p.exists()])
            st.download_button("Download slice CSVs (zip)", data=zip_bytes, file_name="slices.zip")
    if FIGURES_DIR.exists():
        figs = sorted(FIGURES_DIR.glob("*.png"))
        if figs and make_zip_bytes is not None:
            with cols_down[2]:
                zf = make_zip_bytes(figs)
                st.download_button("Download all figures (zip)", data=zf, file_name="figures.zip")

with figures_tab:
    st.markdown("<h4 class='cm-section-title'>Model figures</h4>", unsafe_allow_html=True)
    if FIGURES_DIR.exists():
        figs = sorted(FIGURES_DIR.glob("*.png"))
        if figs:
            n_cols = 3
            rows = [figs[i:i + n_cols] for i in range(0, len(figs), n_cols)]
            for row in rows:
                cols = st.columns(len(row))
                for col, p in zip(cols, row):
                    with col:
                        st.image(str(p), caption=p.name, use_container_width=True)
        else:
            st.caption("No figures saved yet.")
    else:
        st.caption("Figures directory not found.")

st.divider()
st.caption(
    "Ethics: This app avoids row-level outputs. Reports are aggregates only; raw files remain local."
)