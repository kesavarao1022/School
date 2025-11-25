import streamlit as st
import pandas as pd
import numpy as np
import re
from pathlib import Path
from io import StringIO

st.set_page_config(page_title="School Data Explorer", layout="wide")

DATA_DIR = Path(__file__).parent
DEFAULT_CSV = DATA_DIR / "student-scores.csv"


@st.cache_data
def load_csv_from_filelike(f):
    try:
        return pd.read_csv(f)
    except Exception:
        return pd.read_csv(f, encoding="latin-1")


@st.cache_data
def load_default_df():
    if DEFAULT_CSV.exists():
        return pd.read_csv(DEFAULT_CSV)
    return pd.DataFrame()


def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # strip whitespace from column headers and collapse duplicate whitespace
    df.columns = df.columns.str.strip().str.replace(r"\s+", " ", regex=True)
    # attempt numeric conversion for object dtypes
    for col in df.columns:
        if df[col].dtype == object:
            try:
                df[col] = pd.to_numeric(df[col])
            except Exception:
                df[col] = df[col].astype(str)
    return df


def create_filter_controls(df: pd.DataFrame):
    """Build filter widgets for each column and return filter map."""
    filters = {}
    with st.form("filter_form"):
        st.subheader("Filter dataset")
        cols = df.columns.tolist()
        # Two-column layout for better density
        left, right = st.columns(2)
        for i, col in enumerate(cols):
            series = df[col]
            key_prefix = f"filter__{col}"

            # Numeric columns -> range controls
            if pd.api.types.is_numeric_dtype(series):
                # compute min/max with safety
                if not series.dropna().empty:
                    mn = float(np.nanmin(series))
                    mx = float(np.nanmax(series))
                else:
                    mn, mx = 0.0, 0.0
                is_int = pd.api.types.is_integer_dtype(series)

                # Use number_input if min == max (Streamlit slider requires min < max)
                if mn == mx:
                    if is_int:
                        val = (left.number_input(col, min_value=int(mn), max_value=int(mx), value=int(mn), key=f"{key_prefix}__num")
                               if i % 2 == 0 else right.number_input(col, min_value=int(mn), max_value=int(mx), value=int(mn), key=f"{key_prefix}__num"))
                        filters[col] = ("numeric_range", (int(val), int(val)))
                    else:
                        val = (left.number_input(col, min_value=mn, max_value=mx, value=mn, format="%.2f", key=f"{key_prefix}__num")
                               if i % 2 == 0 else right.number_input(col, min_value=mn, max_value=mx, value=mn, format="%.2f", key=f"{key_prefix}__num"))
                        filters[col] = ("numeric_range", (float(val), float(val)))
                else:
                    if is_int:
                        default = (int(mn), int(mx))
                        val = (left.slider(col, int(mn), int(mx), value=default, key=f"{key_prefix}__rng")
                               if i % 2 == 0 else right.slider(col, int(mn), int(mx), value=default, key=f"{key_prefix}__rng"))
                        filters[col] = ("numeric_range", val)
                    else:
                        step = max((mx - mn) / 100, 0.01)
                        default = (mn, mx)
                        val = (left.slider(col, mn, mx, value=default, step=step, key=f"{key_prefix}__rng")
                               if i % 2 == 0 else right.slider(col, mn, mx, value=default, step=step, key=f"{key_prefix}__rng"))
                        filters[col] = ("numeric_range", val)

            # Small-categorical -> multiselect defaulting to all options
            elif series.nunique() <= 12:
                opts = sorted(series.dropna().unique().astype(str).tolist())
                sel = (left.multiselect(col, opts, default=opts, key=f"{key_prefix}__multi") if i % 2 == 0
                       else right.multiselect(col, opts, default=opts, key=f"{key_prefix}__multi"))
                filters[col] = ("multi", sel)

            # Large-cardinality string -> match controls
            else:
                match_type_key = f"{key_prefix}__type"
                value_key = f"{key_prefix}__value"
                if i % 2 == 0:
                    mt = left.selectbox(f"{col} match", ["Contains", "Equals", "Starts with", "Regex", "No filter"], index=0, key=match_type_key)
                    val = left.text_input(f"{col} value", value="", key=value_key)
                else:
                    mt = right.selectbox(f"{col} match", ["Contains", "Equals", "Starts with", "Regex", "No filter"], index=0, key=match_type_key)
                    val = right.text_input(f"{col} value", value="", key=value_key)
                filters[col] = ("string", (mt, val))

        apply_btn = st.form_submit_button("Apply Filters")
        clear_btn = st.form_submit_button("Clear Filters")

        if clear_btn:
            # clear filter widgets (reset session state keys used by this form)
            for k in list(st.session_state.keys()):
                if k.startswith("filter__") or k.startswith("filter__"):
                    st.session_state.pop(k, None)
            st.experimental_rerun()

    # Only return filters once user presses Apply; if not pressed, derive filters from session-state widgets
    return filters


def apply_filters(df: pd.DataFrame, filters):
    df_filtered = df.copy()
    for col, f in filters.items():
        if col not in df_filtered.columns:
            continue
        typ, val = f
        try:
            if typ == "numeric_range":
                lo, hi = val
                df_filtered = df_filtered[df_filtered[col].astype(float).between(float(lo), float(hi))]
            elif typ == "multi":
                if val is None or len(val) == 0:
                    continue
                df_filtered = df_filtered[df_filtered[col].astype(str).isin(val)]
            elif typ == "string":
                mt, v = val
                if not v:
                    continue
                s = df_filtered[col].astype(str).fillna("")
                if mt == "Contains":
                    df_filtered = df_filtered[s.str.contains(v, case=False, na=False)]
                elif mt == "Equals":
                    df_filtered = df_filtered[s.str.lower() == v.lower()]
                elif mt == "Starts with":
                    df_filtered = df_filtered[s.str.lower().str.startswith(v.lower())]
                elif mt == "Regex":
                    try:
                        df_filtered = df_filtered[s.str.contains(v, na=False, regex=True)]
                    except re.error:
                        # ignore invalid regex
                        pass
                # "No filter" -> no-op
        except Exception:
            # ignore errors for a filter and continue
            pass
    return df_filtered


def main():
    st.title("School Data Explorer — Filter only")
    st.markdown("Upload CSV or use the provided default dataset. Build filters per column and click 'Apply Filters' to view the subset.")

    # Sidebar controls
    st.sidebar.header("Data controls")
    uploaded_file = st.sidebar.file_uploader("Upload CSV (optional)", type=["csv"])
    use_default = st.sidebar.checkbox("Use default CSV (student-scores.csv)", value=True)

    # Load dataset
    if uploaded_file:
        try:
            content = uploaded_file.getvalue()
            csv_str = content.decode("utf-8", errors="ignore")
            df_loaded = load_csv_from_filelike(StringIO(csv_str))
        except Exception:
            df_loaded = load_csv_from_filelike(uploaded_file)
    elif use_default and DEFAULT_CSV.exists():
        df_loaded = load_default_df()
    else:
        df_loaded = pd.DataFrame()

    if df_loaded.empty:
        st.info("No data loaded. Upload a CSV or place student-scores.csv next to this script.")
        return

    # Normalize and keep as working df
    df_loaded = normalize_df(df_loaded)
    df_current = df_loaded.copy()  # no editing, just filtering

    # top summary and preview
    c1, c2 = st.columns([3, 1])
    with c1:
        st.write(f"Rows: {len(df_current):,} — Columns: {len(df_current.columns)}")
        st.write("Preview:")
        st.dataframe(df_current.head(10), use_container_width=True)
    with c2:
        st.download_button("Download full CSV", data=df_current.to_csv(index=False).encode("utf-8"),
                           file_name="students_full.csv", mime="text/csv")

    # Filters
    filters = create_filter_controls(df_current)
    filtered = apply_filters(df_current, filters)

    # Results display and CSV export of filtered set
    st.subheader("Filtered Results")
    st.write(f"{len(filtered):,} row(s) matched")
    st.dataframe(filtered.reset_index(drop=True), use_container_width=True)

    st.download_button("Download filtered CSV", data=filtered.to_csv(index=False).encode("utf-8"),
                       file_name="students_filtered.csv", mime="text/csv")


if __name__ == "__main__":
    main()