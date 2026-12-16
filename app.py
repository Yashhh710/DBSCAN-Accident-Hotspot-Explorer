import io
import os
import time
import zipfile
from typing import Dict, List, Optional, Tuple

import folium
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from streamlit_folium import st_folium

EARTH_RADIUS_KM = 6371.0088

st.set_page_config(
    page_title="DBSCAN Hotspot Explorer – Mumbai",
    page_icon="📍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Theme-aware custom styling for clean metric cards and spacing
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.2);
        padding: 0.85rem 1rem;
        border-radius: 0.6rem;
        transition: transform 0.2s ease, border-color 0.2s ease, background-color 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        border-color: rgba(128, 128, 128, 0.4);
    }
    .stButton > button {
        transition: transform 0.18s ease, box-shadow 0.18s ease, opacity 0.18s ease;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
    }
    @keyframes dialogFadeIn {
        from {
            opacity: 0;
            transform: translateY(8px) scale(0.98);
        }
        to {
            opacity: 1;
            transform: translateY(0) scale(1);
        }
    }
    div[data-testid="stDialog"] div[role="dialog"] {
        animation: dialogFadeIn 0.22s cubic-bezier(0.16, 1, 0.3, 1);
    }
    .legend-box {
        padding: 0.75rem 1rem;
        border-radius: 0.5rem;
        border: 1px solid rgba(128, 128, 128, 0.25);
        background-color: rgba(128, 128, 128, 0.06);
        font-size: 0.9rem;
    }
    /* Upload section: clean dashed dropzone that follows the active theme */
    section[data-testid="stFileUploaderDropzone"] {
        border: 1.5px dashed rgba(128, 128, 128, 0.45);
        border-radius: 0.75rem;
        background-color: rgba(128, 128, 128, 0.05);
        padding: 1.1rem 1rem;
    }
    section[data-testid="stFileUploaderDropzone"]:hover {
        border-color: rgba(128, 128, 128, 0.75);
    }
    .upload-title {
        font-size: 1.05rem;
        font-weight: 600;
        margin-bottom: 0.1rem;
    }
    .upload-sub {
        font-size: 0.88rem;
        opacity: 0.7;
        margin-bottom: 0.6rem;
    }
    .dataset-pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        border: 1px solid rgba(128, 128, 128, 0.35);
        background-color: rgba(128, 128, 128, 0.08);
        font-size: 0.85rem;
        word-break: break-all;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def find_dataset_path() -> Optional[str]:
    """Locate the existing CSV dataset without modifying it."""
    candidates = [
        os.path.join("dataset", "incident_reports.csv"),
        "incident_reports.csv",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def detect_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Automatically identify latitude, longitude, incident_id, type, date, time, and area columns."""
    cols_lower = {c.lower().strip(): c for c in df.columns}

    def match(candidates):
        for cand in candidates:
            if cand in cols_lower:
                return cols_lower[cand]
        for col_l, orig in cols_lower.items():
            if any(cand in col_l for cand in candidates):
                return orig
        return None

    return {
        "incident_id": match(["incident_id", "id", "report_id", "case_id"]),
        "latitude": match(["latitude", "lat"]),
        "longitude": match(["longitude", "lon", "lng", "long"]),
        "incident_type": match(["incident_type", "type", "category", "crime_type"]),
        "incident_date": match(["incident_date", "date"]),
        "incident_time": match(["incident_time", "time"]),
        "area": match(["area", "locality", "neighborhood", "location", "ward"]),
    }


def validate_dataframe(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Optional[str]], Dict[str, int]]:
    """Detect columns, validate coordinates, and report excluded records for any DataFrame."""
    col_map = detect_columns(raw_df)

    stats = {
        "total_raw": len(raw_df),
        "missing_coords": 0,
        "out_of_range_coords": 0,
        "duplicates": int(raw_df.duplicated().sum()),
    }

    lat_col = col_map["latitude"]
    lon_col = col_map["longitude"]
    if lat_col is None or lon_col is None:
        return raw_df, pd.DataFrame(), col_map, stats

    df = raw_df.copy()
    df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce")
    df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce")

    missing_mask = df[lat_col].isna() | df[lon_col].isna()
    stats["missing_coords"] = int(missing_mask.sum())

    valid_range_mask = (
        ~missing_mask
        & df[lat_col].between(-90.0, 90.0)
        & df[lon_col].between(-180.0, 180.0)
    )
    stats["out_of_range_coords"] = int((~missing_mask & ~valid_range_mask).sum())

    valid_df = df[valid_range_mask].copy().reset_index(drop=True)
    return raw_df, valid_df, col_map, stats


@st.cache_data
def load_and_validate_data(path: str) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Optional[str]], Dict[str, int]]:
    """Load the default CSV from disk (cached), validate coordinates, and report excluded records."""
    return validate_dataframe(pd.read_csv(path))


def load_uploaded_data(file_bytes: bytes) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Optional[str]], Dict[str, int]]:
    """Parse and validate an uploaded CSV from raw bytes (intentionally not cached)."""
    last_exc: Optional[Exception] = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            raw_df = pd.read_csv(io.BytesIO(file_bytes), encoding=encoding)
            return validate_dataframe(raw_df)
        except UnicodeDecodeError as exc:
            last_exc = exc
            continue
    raise ValueError(f"Could not decode the file as UTF-8 or Latin-1 text ({last_exc}).")


def run_dbscan(df: pd.DataFrame, lat_col: str, lon_col: str, eps_km: float, min_samples: int) -> np.ndarray:
    """Run Scikit-learn DBSCAN with Haversine distance on radian coordinates."""
    coords_rad = np.radians(df[[lat_col, lon_col]].to_numpy())
    eps_rad = eps_km / EARTH_RADIUS_KM
    model = DBSCAN(eps=eps_rad, min_samples=min_samples, metric="haversine", algorithm="ball_tree")
    return model.fit_predict(coords_rad)


def evaluate_dbscan_grid(
    df: pd.DataFrame,
    lat_col: str,
    lon_col: str,
    current_eps: float,
    current_min_samples: int,
    progress_callback=None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate DBSCAN parameter combinations and build k_evaluation & model_comparison DataFrames."""
    coords_rad = np.radians(df[[lat_col, lon_col]].to_numpy())
    eps_grid = [0.2, 0.35, 0.5, 0.75, 1.0, 1.5]
    ms_grid = [3, 5, 8, 12]

    combos = [(e, ms) for e in eps_grid for ms in ms_grid]
    if (round(current_eps, 4), int(current_min_samples)) not in [(round(e, 4), ms) for e, ms in combos]:
        combos.append((round(current_eps, 4), int(current_min_samples)))

    rows = []
    for combo_idx, (eps_val, ms_val) in enumerate(combos, start=1):
        t0 = time.perf_counter()
        eps_rad = eps_val / EARTH_RADIUS_KM
        lbls = DBSCAN(eps=eps_rad, min_samples=ms_val, metric="haversine", algorithm="ball_tree").fit_predict(coords_rad)
        elapsed = time.perf_counter() - t0

        non_noise_mask = lbls != -1
        unique_clusters = [c for c in set(lbls) if c != -1]
        n_clusters = len(unique_clusters)
        n_noise = int((lbls == -1).sum())
        noise_pct = round((n_noise / len(df)) * 100.0, 2) if len(df) > 0 else 0.0

        sil_score = np.nan
        if n_clusters >= 2 and int(non_noise_mask.sum()) > n_clusters:
            try:
                sil_score = round(
                    float(silhouette_score(coords_rad[non_noise_mask], lbls[non_noise_mask], metric="haversine")),
                    4,
                )
            except Exception:
                sil_score = np.nan

        rows.append(
            {
                "epsilon_km": eps_val,
                "min_samples": ms_val,
                "n_clusters": n_clusters,
                "n_noise": n_noise,
                "noise_percentage": noise_pct,
                "silhouette_score": sil_score,
                "execution_time_sec": round(elapsed, 4),
            }
        )
        if progress_callback is not None:
            progress_callback(combo_idx, len(combos))

    eval_df = pd.DataFrame(rows)
    comp_df = eval_df.copy()
    valid_sil = comp_df["silhouette_score"].notna() & (comp_df["n_clusters"] >= 2)
    comp_df["is_best_candidate"] = False
    comp_df["selection_criteria"] = "Highest Haversine silhouette score among configs with >=2 clusters (tie-breaker: lowest noise %); dataset-specific, not universally optimal."
    if valid_sil.any():
        best_idx = (
            comp_df[valid_sil]
            .sort_values(by=["silhouette_score", "noise_percentage"], ascending=[False, True])
            .index[0]
        )
        comp_df.loc[best_idx, "is_best_candidate"] = True

    return eval_df, comp_df


def generate_ml_exports(
    raw_df: pd.DataFrame,
    clustered_df: pd.DataFrame,
    col_map: Dict[str, Optional[str]],
    eps_km: float,
    min_samples: int,
    output_dir: str = "outputs",
    progress_callback=None,
) -> Tuple[Dict[str, pd.DataFrame], bytes]:
    """Generate all 8 CSV files in outputs/ (UTF-8 with BOM for Excel) and a ZIP archive."""
    os.makedirs(output_dir, exist_ok=True)
    lat_col = col_map["latitude"]
    lon_col = col_map["longitude"]

    clusters_only_df = clustered_df[clustered_df["cluster"] != -1].copy().reset_index(drop=True)
    noise_only_df = clustered_df[clustered_df["cluster"] == -1].copy().reset_index(drop=True)

    n_files = 8
    grid_state = {"total": 0}

    def _grid_progress(done: int, total: int) -> None:
        grid_state["total"] = total
        if progress_callback is not None:
            progress_callback(
                f"Evaluating DBSCAN configuration {done} of {total} on {len(clustered_df):,} records",
                done,
                total + n_files,
            )

    k_eval_df, model_comp_df = evaluate_dbscan_grid(
        clustered_df, lat_col, lon_col, eps_km, min_samples, progress_callback=_grid_progress
    )

    # Reproducible 80/20 partition (documented as optional for unsupervised DBSCAN)
    shuffled = clustered_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    split_idx = int(len(shuffled) * 0.8)
    train_df = shuffled.iloc[:split_idx].copy()
    test_df = shuffled.iloc[split_idx:].copy()

    not_trained_df = test_df.copy()
    not_trained_df["exclusion_reason"] = "Held-out 20% reproducible partition (DBSCAN is unsupervised; not used for predictive fitting)"

    exports: Dict[str, pd.DataFrame] = {
        "clustered_data.csv": clustered_df,
        "clusters.csv": clusters_only_df,
        "noise_data.csv": noise_only_df,
        "k_evaluation.csv": k_eval_df,
        "model_comparison.csv": model_comp_df,
        "train_data.csv": train_df,
        "test_data.csv": test_df,
        "not_trained_data.csv": not_trained_df,
    }

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_idx, (filename, df_out) in enumerate(exports.items(), start=1):
            file_path = os.path.join(output_dir, filename)
            df_out.to_csv(file_path, index=False, encoding="utf-8-sig")
            zf.write(file_path, arcname=filename)
            if progress_callback is not None:
                progress_callback(
                    f"Writing file {file_idx} of {n_files}: {filename}",
                    grid_state["total"] + file_idx,
                    grid_state["total"] + n_files,
                )

    zip_path = os.path.join(output_dir, "dbscan_results.zip")
    with open(zip_path, "wb") as f:
        f.write(zip_buffer.getvalue())

    return exports, zip_buffer.getvalue()


def get_cluster_palette(cluster_ids) -> Dict[int, str]:
    """Assign distinct hex colors to each cluster ID; noise (-1) is grey."""
    palette = [
        "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
        "#42d4f4", "#f032e6", "#bfef45", "#fabed4", "#469990",
        "#dcbeff", "#9a6324", "#800000", "#aaffc3", "#808000",
        "#000075", "#a9a9a9",
    ]
    colors = {-1: "#7f8c8d"}
    non_noise = sorted([c for c in cluster_ids if c != -1])
    for idx, cid in enumerate(non_noise):
        colors[cid] = palette[idx % len(palette)]
    return colors


def build_folium_map(
    df: pd.DataFrame,
    col_map: Dict[str, Optional[str]],
    cluster_colors: Dict[int, str],
    map_theme: str,
    progress_callback=None,
) -> folium.Map:
    """Build interactive Folium map of Mumbai with cluster and noise markers."""
    lat_col = col_map["latitude"]
    lon_col = col_map["longitude"]
    center_lat = float(df[lat_col].mean())
    center_lon = float(df[lon_col].mean())

    tiles = "CartoDB dark_matter" if map_theme == "Dark" else "OpenStreetMap"
    m = folium.Map(location=[center_lat, center_lon], zoom_start=11, tiles=tiles, control_scale=True)

    total_rows = len(df)
    for row_idx, (_, row) in enumerate(df.iterrows(), start=1):
        if progress_callback is not None and (row_idx % 250 == 0 or row_idx == total_rows):
            progress_callback(row_idx, total_rows)
        cid = int(row["cluster"])
        color = cluster_colors.get(cid, "#7f8c8d")
        is_noise = cid == -1

        inc_id = row[col_map["incident_id"]] if col_map["incident_id"] else "N/A"
        inc_type = row[col_map["incident_type"]] if col_map["incident_type"] else "N/A"
        area = row[col_map["area"]] if col_map["area"] else "N/A"
        lat_val = float(row[lat_col])
        lon_val = float(row[lon_col])
        cluster_label = "Noise (-1)" if is_noise else f"Cluster {cid}"

        popup_html = (
            f"<div style='font-family: sans-serif; font-size: 13px; min-width: 180px;'>"
            f"<b>Incident ID:</b> {inc_id}<br>"
            f"<b>Type:</b> {inc_type}<br>"
            f"<b>Locality:</b> {area}<br>"
            f"<b>Cluster:</b> {cluster_label}<br>"
            f"<b>Coords:</b> {lat_val:.5f}, {lon_val:.5f}"
            f"</div>"
        )

        folium.CircleMarker(
            location=[lat_val, lon_val],
            radius=4 if is_noise else 6,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.45 if is_noise else 0.85,
            weight=1,
            popup=folium.Popup(popup_html, max_width=260),
        ).add_to(m)

    return m


# ---------------- Upload Dialog ----------------
@st.dialog("Upload Your Data")
def upload_data_dialog() -> None:
    """Modal popup for uploading a custom CSV incident dataset."""
    st.markdown(
        "Drag and drop your own incident CSV to analyse it with the same dashboard. "
        "Latitude, longitude, ID, type, date, time and area columns are detected automatically."
    )
    uploaded_file = st.file_uploader(
        "Upload incident dataset (CSV)",
        type=["csv"],
        accept_multiple_files=False,
        key="dialog_uploaded_csv",
        help="CSV file with at least latitude and longitude columns.",
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        file_meta = (uploaded_file.name, uploaded_file.size)
        try:
            file_bytes = uploaded_file.getvalue()
            if not file_bytes:
                st.error(f"`{uploaded_file.name}` is empty. Please upload a non-empty CSV file.")
            else:
                up_raw, up_valid, up_col_map, up_stats = load_uploaded_data(file_bytes)
                if up_raw.empty:
                    st.error(f"`{uploaded_file.name}` has no rows. Please upload a CSV with incident records.")
                elif up_col_map["latitude"] is None or up_col_map["longitude"] is None:
                    st.warning(
                        f"`{uploaded_file.name}` does not contain individual **latitude** and **longitude** columns "
                        "(e.g., it may be an aggregate accident statistics table). "
                        "DBSCAN geospatial clustering requires coordinate columns.\n\n"
                        f"**Columns found:** `{', '.join(map(str, up_raw.columns))}`"
                    )
                elif up_valid.empty:
                    st.error(
                        f"`{uploaded_file.name}` has no valid coordinate records "
                        f"({up_stats['missing_coords']} missing, {up_stats['out_of_range_coords']} out of range)."
                    )
                else:
                    st.success(
                        f"Validated `{uploaded_file.name}`: **{len(up_valid):,}** valid records "
                        f"out of **{up_stats['total_raw']:,}** total "
                        f"({up_stats['missing_coords'] + up_stats['out_of_range_coords']:,} excluded)."
                    )
                    if st.button("Submit & Analyze", type="primary", width="stretch", key="submit_upload"):
                        st.session_state["last_uploaded_meta"] = file_meta
                        st.session_state["uploaded_csv_name"] = uploaded_file.name
                        st.session_state["uploaded_csv_bytes"] = file_bytes
                        st.session_state["dataset_version"] = st.session_state.get("dataset_version", 0) + 1
                        st.rerun(scope="app")
        except pd.errors.EmptyDataError:
            st.error(f"`{uploaded_file.name}` is empty or has no readable columns.")
        except Exception as exc:
            st.error(f"Could not read `{uploaded_file.name}`: {exc}")

    if st.session_state.get("uploaded_csv_bytes") is not None:
        st.caption(f"Currently active: `{st.session_state.get('uploaded_csv_name')}`")
        if st.button("Reset to Default Dataset", width="stretch"):
            st.session_state.pop("uploaded_csv_name", None)
            st.session_state.pop("uploaded_csv_bytes", None)
            st.session_state.pop("last_uploaded_meta", None)
            st.session_state["dataset_version"] = st.session_state.get("dataset_version", 0) + 1
            st.rerun(scope="app")


# ---------------- Header ----------------
header_col, action_col = st.columns([6, 1.5], vertical_alignment="center")
with header_col:
    st.title("DBSCAN Hotspot Explorer")
    st.caption("Geospatial Street Incident Clustering and Analysis – Mumbai")
with action_col:
    if st.button("Upload Data", type="primary", use_container_width=True):
        upload_data_dialog()

raw_df = valid_df = None
col_map: Dict[str, Optional[str]] = {}
load_stats: Dict[str, int] = {}
dataset_name = "incident_reports.csv (default)"
using_upload = False
upload_error: Optional[str] = None

uploaded_name: Optional[str] = st.session_state.get("uploaded_csv_name")
uploaded_bytes: Optional[bytes] = st.session_state.get("uploaded_csv_bytes")

# Try the uploaded dataset first; any problem falls back to the default dataset.
if uploaded_bytes is not None and uploaded_name is not None:
    try:
        up_raw, up_valid, up_col_map, up_stats = load_uploaded_data(uploaded_bytes)
        if up_raw.empty:
            upload_error = f"`{uploaded_name}` is empty. Please upload a CSV with incident records."
        elif up_col_map["latitude"] is None or up_col_map["longitude"] is None:
            upload_error = (
                f"`{uploaded_name}` is missing latitude/longitude columns. "
                f"Columns found: {list(up_raw.columns)}"
            )
        elif up_valid.empty:
            upload_error = (
                f"`{uploaded_name}` has no valid coordinate records "
                f"({up_stats['missing_coords']} missing, {up_stats['out_of_range_coords']} out of range)."
            )
        else:
            raw_df, valid_df, col_map, load_stats = up_raw, up_valid, up_col_map, up_stats
            dataset_name = uploaded_name
            using_upload = True
    except pd.errors.EmptyDataError:
        upload_error = f"`{uploaded_name}` is empty or has no readable columns."
    except Exception as exc:
        upload_error = f"`{uploaded_name}` is not a valid CSV file: {exc}"

# Fall back to the default dataset when nothing (valid) was uploaded.
if not using_upload:
    dataset_path = find_dataset_path()
    if dataset_path is None:
        if upload_error:
            st.error(upload_error)
        st.error(
            "Dataset not found. Please place `incident_reports.csv` in `dataset/incident_reports.csv` "
            "or in the project root directory, or upload a CSV above."
        )
        st.stop()

    try:
        raw_df, valid_df, col_map, load_stats = load_and_validate_data(dataset_path)
    except Exception as exc:
        st.error(f"Failed to read dataset `{dataset_path}`: {exc}")
        st.stop()
    dataset_name = f"{os.path.basename(dataset_path)} (default)"

    if upload_error:
        st.error(f"Upload rejected: {upload_error} Showing the default dataset instead.")

if raw_df.empty:
    st.error("The dataset is empty. Please provide a valid CSV with incident records.")
    st.stop()

if col_map["latitude"] is None or col_map["longitude"] is None:
    st.error(
        f"Required coordinate columns (latitude/longitude) were not found in `{dataset_name}`. "
        f"Available columns: {list(raw_df.columns)}"
    )
    st.stop()

if valid_df.empty:
    st.error("No valid coordinate records remain after validation.")
    st.stop()

excluded_total = load_stats["missing_coords"] + load_stats["out_of_range_coords"]

# Upload status summary (only when a custom dataset is active)
if using_upload:
    st.success(f"Upload successful: `{dataset_name}` is now the active dataset.")
    u1, u2, u3 = st.columns(3)
    u1.metric("Total Records", f"{load_stats['total_raw']:,}")
    u2.metric("Valid Records", f"{len(valid_df):,}")
    u3.metric("Excluded Records", f"{excluded_total:,}")
    if excluded_total > 0:
        st.warning(
            f"Excluded {load_stats['missing_coords']} rows with missing coordinates and "
            f"{load_stats['out_of_range_coords']} rows with out-of-range coordinates "
            "(latitude must be -90 to 90, longitude -180 to 180)."
        )
    with st.expander("Detected columns"):
        st.table(
            pd.DataFrame(
                {
                    "Field": [k.replace("_", " ").title() for k in col_map],
                    "Matched column": [v if v is not None else "— not found —" for v in col_map.values()],
                }
            )
        )

# ---------------- Sidebar: B. DBSCAN Controls ----------------
st.sidebar.subheader("Current Dataset")
st.sidebar.markdown(f"<span class='dataset-pill'>{dataset_name}</span>", unsafe_allow_html=True)
st.sidebar.caption("Custom upload" if using_upload else "Default dataset")
st.sidebar.markdown("---")

st.sidebar.header("DBSCAN Controls")
eps_km = st.sidebar.slider(
    "Epsilon (Radius in km)",
    min_value=0.10,
    max_value=3.00,
    value=0.50,
    step=0.05,
    help="Maximum distance (km) between two incidents to be considered neighbors.",
)
min_samples = st.sidebar.slider(
    "Minimum Samples",
    min_value=2,
    max_value=30,
    value=5,
    step=1,
    help="Minimum number of incidents required to form a dense hotspot.",
)
map_theme = st.sidebar.radio("Map Theme", ["Light", "Dark"], index=0, horizontal=True)

st.sidebar.markdown("---")
st.sidebar.subheader("Dataset Validation")
st.sidebar.write(f"**Source:** `{dataset_name}`")
st.sidebar.write(f"**Total Rows:** {load_stats['total_raw']}")
st.sidebar.write(f"**Valid Rows:** {len(valid_df)}")
st.sidebar.write(f"**Excluded Rows:** {excluded_total}")
if excluded_total > 0:
    st.sidebar.warning(
        f"Excluded {load_stats['missing_coords']} missing and "
        f"{load_stats['out_of_range_coords']} out-of-range coordinate rows."
    )

# Run DBSCAN
labels = run_dbscan(valid_df, col_map["latitude"], col_map["longitude"], eps_km, min_samples)
clustered_df = valid_df.copy()
clustered_df["cluster"] = labels

unique_clusters = sorted([c for c in set(labels) if c != -1])
n_clusters = len(unique_clusters)
n_noise = int((labels == -1).sum())
noise_pct = (n_noise / len(clustered_df)) * 100.0 if len(clustered_df) > 0 else 0.0

# ---------------- A. Overview ----------------
st.subheader("A. Overview")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Total Incidents", f"{load_stats['total_raw']:,}")
m2.metric("Valid Records", f"{len(clustered_df):,}")
m3.metric("Detected Hotspots", f"{n_clusters}")
m4.metric("Noise Incidents", f"{n_noise:,}")
m5.metric("Noise Percentage", f"{noise_pct:.1f}%")

if n_clusters == 0:
    st.info(
        "No clusters were detected with the current Epsilon and Minimum Samples settings. "
        "All points are classified as noise (-1). Try increasing Epsilon or decreasing Minimum Samples."
    )

# ---------------- C. Interactive Map ----------------
st.subheader("C. Interactive Mumbai Hotspot Map")
cluster_colors = get_cluster_palette(set(labels))

map_col, legend_col = st.columns([4, 1])
with map_col:
    try:
        map_bar = None
        map_progress_cb = None
        if len(clustered_df) > 2000:  # only show a progress bar for large datasets
            map_bar = st.progress(0.0, text=f"Plotting 0 of {len(clustered_df):,} incidents on the map")

            def map_progress_cb(done: int, total: int) -> None:
                map_bar.progress(done / total, text=f"Plotting {done:,} of {total:,} incidents on the map")

        folium_map = build_folium_map(clustered_df, col_map, cluster_colors, map_theme, progress_callback=map_progress_cb)
        if map_bar is not None:
            map_bar.empty()
        st_folium(folium_map, width=None, height=520, returned_objects=[])
    except Exception as exc:
        st.error(f"Map rendering error: {exc}")

with legend_col:
    st.markdown("**Map Legend**")
    legend_items = [
        f"<div style='margin-bottom:6px;'><span style='display:inline-block;width:12px;height:12px;"
        f"border-radius:50%;background:{cluster_colors[-1]};margin-right:8px;'></span>Noise (-1): {n_noise}</div>"
    ]
    cluster_counts = clustered_df[clustered_df["cluster"] != -1]["cluster"].value_counts().sort_index()
    for cid, count in cluster_counts.head(15).items():
        legend_items.append(
            f"<div style='margin-bottom:4px;'><span style='display:inline-block;width:12px;height:12px;"
            f"border-radius:50%;background:{cluster_colors[cid]};margin-right:8px;'></span>"
            f"Cluster {cid}: {count}</div>"
        )
    if len(cluster_counts) > 15:
        legend_items.append(f"<div style='color:gray;'>... +{len(cluster_counts) - 15} more clusters</div>")
    st.markdown(f"<div class='legend-box'>{''.join(legend_items)}</div>", unsafe_allow_html=True)

# ---------------- D. Analytics ----------------
st.subheader("D. Analytics")
chart_c1, chart_c2 = st.columns(2)

with chart_c1:
    st.markdown("**Incidents per Cluster**")
    if n_clusters > 0:
        counts_df = (
            clustered_df[clustered_df["cluster"] != -1]["cluster"]
            .value_counts()
            .sort_index()
            .reset_index()
        )
        counts_df.columns = ["Cluster", "Incidents"]
        fig, ax = plt.subplots(figsize=(6, 3.8))
        sns.barplot(data=counts_df, x="Cluster", y="Incidents", palette="viridis", ax=ax)
        ax.set_xlabel("Cluster ID")
        ax.set_ylabel("Number of Incidents")
        ax.set_title("Cluster Size Distribution")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("No clusters available to plot.")

with chart_c2:
    st.markdown("**Incident Type Distribution**")
    if col_map["incident_type"] is not None:
        type_counts = clustered_df[col_map["incident_type"]].value_counts().reset_index()
        type_counts.columns = ["Incident Type", "Count"]
        fig, ax = plt.subplots(figsize=(6, 3.8))
        sns.barplot(data=type_counts, y="Incident Type", x="Count", palette="magma", ax=ax)
        ax.set_xlabel("Count")
        ax.set_ylabel("")
        ax.set_title("Incidents by Type")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Incident type column not found in dataset.")

st.markdown("**Parameter Comparison (Epsilon Sensitivity)**")
eps_grid = [0.2, 0.35, 0.5, 0.75, 1.0, 1.5]
exp_rows = []
for e in eps_grid:
    lbls = run_dbscan(clustered_df, col_map["latitude"], col_map["longitude"], e, min_samples)
    nc = len([c for c in set(lbls) if c != -1])
    nn = int((lbls == -1).sum())
    exp_rows.append({"Epsilon (km)": e, "Clusters": nc, "Noise %": round((nn / len(clustered_df)) * 100, 1)})
exp_df = pd.DataFrame(exp_rows)

fig, ax1 = plt.subplots(figsize=(9, 3.2))
ax2 = ax1.twinx()
ax1.plot(exp_df["Epsilon (km)"], exp_df["Clusters"], marker="o", color="#2ecc71", label="Clusters")
ax2.plot(exp_df["Epsilon (km)"], exp_df["Noise %"], marker="s", color="#e74c3c", linestyle="--", label="Noise %")
ax1.set_xlabel("Epsilon (km)")
ax1.set_ylabel("Number of Clusters", color="#2ecc71")
ax2.set_ylabel("Noise Percentage (%)", color="#e74c3c")
ax1.set_title(f"DBSCAN Sensitivity at Min Samples = {min_samples}")
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

# ---------------- E. Data Preview ----------------
st.subheader("E. Data Preview & Export")
st.dataframe(clustered_df, use_container_width=True, height=300)

csv_bytes = clustered_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Clustering Results (CSV)",
    data=csv_bytes,
    file_name=f"mumbai_dbscan_eps{eps_km}_min{min_samples}.csv",
    mime="text/csv",
)

# Save current DBSCAN configuration metadata
if st.sidebar.button("Save Current Config to dbscan_model.pkl"):
    config = {
        "algorithm": "DBSCAN",
        "epsilon_km": eps_km,
        "epsilon_radians": eps_km / EARTH_RADIUS_KM,
        "min_samples": min_samples,
        "metric": "haversine",
        "earth_radius_km": EARTH_RADIUS_KM,
        "note": "Unsupervised clustering configuration metadata (not a trained predictive model).",
    }
    joblib.dump(config, "dbscan_model.pkl")
    st.sidebar.success("Saved configuration to `dbscan_model.pkl`.")

# ---------------- F. ML Results & CSV Exports ----------------
st.subheader("F. ML Results & CSV Exports")
st.caption(
    "Automatically generated for the current DBSCAN parameters "
    f"(Epsilon = {eps_km} km, Min Samples = {min_samples}). "
    "Note: DBSCAN is unsupervised; train/test partitions are optional reproducible splits for independent comparison."
)

export_key = (st.session_state.get("dataset_version", 0), dataset_name, float(eps_km), int(min_samples))

# Default dataset: exports are generated automatically (as before).
# Uploaded dataset: nothing from a previous dataset is shown; exports are generated on request.
if using_upload and st.session_state.get("exports_requested_key") != export_key:
    st.info(
        f"Exports for `{dataset_name}` have not been generated yet. "
        "Generating all 8 CSV files can take a while on large datasets."
    )
    if st.button("Generate ML Results & CSV Exports", type="primary", key="generate_exports"):
        st.session_state["exports_requested_key"] = export_key
        st.rerun()
    st.stop()

try:
    cached = st.session_state.get("exports_cache")
    if cached is not None and cached[0] == export_key:
        exports_dict, zip_bytes = cached[1], cached[2]
    else:
        export_bar = st.progress(0.0, text=f"Preparing exports for {len(clustered_df):,} records...")

        def export_progress_cb(label: str, done: int, total: int) -> None:
            export_bar.progress(min(done / total, 1.0), text=f"{label}  ({int(done / total * 100)}% complete)")

        exports_dict, zip_bytes = generate_ml_exports(
            raw_df, clustered_df, col_map, eps_km, min_samples, progress_callback=export_progress_cb
        )
        export_bar.empty()
        st.session_state["exports_cache"] = (export_key, exports_dict, zip_bytes)
    st.success(f"All {len(exports_dict)} CSV exports and `dbscan_results.zip` are ready in `outputs/`.")

    ex1, ex2, ex3, ex4 = st.columns(4)
    ex1.metric("Generated CSV Files", f"{len(exports_dict)}")
    ex2.metric("Clustered Incidents", f"{len(exports_dict['clusters.csv']):,}")
    ex3.metric("Noise Incidents", f"{len(exports_dict['noise_data.csv']):,}")
    ex4.metric("Detected Clusters", f"{n_clusters}")

    st.download_button(
        label="Download All Results (dbscan_results.zip)",
        data=zip_bytes,
        file_name=f"dbscan_results_eps{eps_km}_min{min_samples}.zip",
        mime="application/zip",
        type="primary",
    )

    for fname, df_export in exports_dict.items():
        with st.expander(f"{fname} — {len(df_export):,} records"):
            st.dataframe(df_export.head(100), use_container_width=True, height=220)
            st.download_button(
                label=f"Download {fname}",
                data=df_export.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
                file_name=fname,
                mime="text/csv",
                key=f"dl_{fname}",
            )
except Exception as exc:
    st.error(f"Failed to generate ML exports: {exc}")