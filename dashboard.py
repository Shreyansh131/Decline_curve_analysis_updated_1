import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from io import BytesIO
from scipy.optimize import curve_fit

st.set_page_config(page_title="DCA Dashboard", layout="wide")
st.title("📊 Decline Curve Analysis (DCA) Dashboard")

# ─────────────────────────────────────────
# Session state
# ─────────────────────────────────────────
for k, v in {
    "combined_df":        pd.DataFrame(),
    "downloaded_wells":   [],
    "dl_count":           0,
    "start_slider":       0,
    "f_start_slider":     0,
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────
@st.cache_data
def load_file(file):
    return pd.read_csv(file) if file.name.endswith(".csv") else pd.read_excel(file)

@st.cache_data
def clean_data(df, date_col, rate_col):
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[rate_col] = pd.to_numeric(df[rate_col], errors="coerce")
    return df.dropna(subset=[date_col, rate_col])

def rmse(a, b):
    return np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2))

def exponential(qi, Di, t):   return qi * np.exp(-Di * t)
def hyperbolic(qi, Di, b, t): return qi / ((1 + b * Di * t) ** (1 / b))
def harmonic(qi, Di, t):      return qi / (1 + Di * t)

def fit_dca(actual, t_pos, mask, model="Hyperbolic"):
    q_seg = actual[mask]
    t_seg = t_pos[mask]
    qi_guess = float(q_seg[0]) if len(q_seg) > 0 else 1.0
    try:
        if model == "Exponential":
            popt, _ = curve_fit(
                lambda t, qi, Di: exponential(qi, Di, t),
                t_seg, q_seg,
                p0=[qi_guess, 0.3],
                bounds=([0, 1e-6], [qi_guess * 5, 5.0]),
                maxfev=5000,
            )
            return popt[0], popt[1], 0.5
        elif model == "Hyperbolic":
            popt, _ = curve_fit(
                lambda t, qi, Di, b: hyperbolic(qi, Di, b, t),
                t_seg, q_seg,
                p0=[qi_guess, 0.3, 0.5],
                bounds=([0, 1e-6, 0.01], [qi_guess * 5, 5.0, 1.0]),
                maxfev=5000,
            )
            return popt[0], popt[1], popt[2]
        elif model == "Harmonic":
            popt, _ = curve_fit(
                lambda t, qi, Di: harmonic(qi, Di, t),
                t_seg, q_seg,
                p0=[qi_guess, 0.3],
                bounds=([0, 1e-6], [qi_guess * 5, 5.0]),
                maxfev=5000,
            )
            return popt[0], popt[1], 0.5
    except Exception:
        return qi_guess, 0.3, 0.5

def make_dl_name(count):
    if count == 0:   return "DCA.xlsx"
    if count == 1:   return "DCA_updated.xlsx"
    return f"DCA_updated_{count}.xlsx"

def to_excel_bytes(df):
    out = BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        df.to_excel(w, index=False)
    return out.getvalue()

# ─────────────────────────────────────────
# File upload
# ─────────────────────────────────────────
file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])
if file is None:
    st.stop()

df = load_file(file)
st.subheader("🔍 Data Preview")
st.dataframe(df.head())

# ─────────────────────────────────────────
# Sidebar — Column Selection
# ─────────────────────────────────────────
sb = st.sidebar
sb.header("⚙️ Column Selection")
well_col = sb.selectbox("Well ID Column", df.columns)
date_col = sb.selectbox("Date Column",    df.columns)
rate_col = sb.selectbox("Rate Column",    df.columns)

# ── NEW: Optional filter columns ─────────────────────────────
sb.markdown("---")
sb.header("🔧 Filter Columns (Optional)")

_none = "— None —"
_col_opts = [_none] + list(df.columns)

status_col_raw = sb.selectbox(
    "Well Status Column  (Live / Dead)",
    _col_opts,
    help="Column whose values distinguish live wells from dead ones.",
)
status_col = None if status_col_raw == _none else status_col_raw

type_col_raw = sb.selectbox(
    "Well Type Column  (Production / Injection)",
    _col_opts,
    help="Column whose values distinguish producers from injectors.",
)
type_col = None if type_col_raw == _none else type_col_raw
# ─────────────────────────────────────────────────────────────

sb.markdown("---")
sb.header("🗺️ Field Selection")
field_col_options = [_none] + list(df.columns)
field_col_raw = sb.selectbox(
    "Field Column (optional)",
    field_col_options,
    help="Select the column that identifies which field a well belongs to.",
)
field_col = None if field_col_raw == _none else field_col_raw

view_mode = "Well View"
if field_col:
    view_mode = sb.radio(
        "🔭 View Mode",
        ["Well View", "Field View"],
        horizontal=True,
    )

df = clean_data(df, date_col, rate_col)

# ══════════════════════════════════════════════════════════════
#  FIELD VIEW
# ══════════════════════════════════════════════════════════════
if view_mode == "Field View" and field_col:

    sb.markdown("---")
    sb.header("🛢️ Field Picker")
    available_fields = sorted(df[field_col].dropna().unique().tolist())
    selected_field   = sb.selectbox("Select Field", available_fields)

    # ── NEW: Well Status & Type filters (Field View) ──────────
    field_base = df[df[field_col] == selected_field]

    if status_col:
        status_vals   = sorted(field_base[status_col].dropna().unique().tolist())
        status_filter = sb.selectbox(
            "🟢 Well Status",
            ["All"] + status_vals,
            key="f_status_filter",
        )
        if status_filter != "All":
            field_base = field_base[field_base[status_col] == status_filter]

    if type_col:
        type_vals   = sorted(field_base[type_col].dropna().unique().tolist())
        type_filter = sb.selectbox(
            "🔵 Well Type",
            ["All"] + type_vals,
            key="f_type_filter",
        )
        if type_filter != "All":
            field_base = field_base[field_base[type_col] == type_filter]
    # ──────────────────────────────────────────────────────────

    # Aggregate filtered wells by date
    field_df = (
        field_base
        .groupby(date_col, as_index=False)[rate_col]
        .sum()
        .sort_values(date_col)
        .reset_index(drop=True)
    )

    if field_df.empty:
        st.warning("No data available for the selected field / status / type combination.")
        st.stop()

    f_actual   = field_df[rate_col].values
    f_dates    = field_df[date_col]
    f_n        = len(field_df)
    f_peak_idx = int(np.argmax(f_actual))

    wells_in_field = sorted(field_base[well_col].dropna().unique().tolist())

    if ("last_field" not in st.session_state or
            st.session_state.last_field != selected_field):
        st.session_state.f_start_slider = 0
        st.session_state.last_field = selected_field

    # ── DCA Start Point ───────────────────────────────────────
    sb.header("📍 DCA Start Point")
    f_start_mode = sb.radio(
        "Mode:",
        ["Slider + Peak Finder", "Exact Date Picker", "Manual Input"],
        horizontal=False, key="f_start_mode",
    )

    if f_start_mode == "Slider + Peak Finder":
        if sb.button("📈 Jump to Peak Rate", key="f_peak_btn"):
            st.session_state.f_start_slider = f_peak_idx
        f_start_idx = sb.slider(
            "Drag to select start index",
            min_value=0, max_value=f_n - 2,
            key="f_start_slider",
        )
        lo = max(0, f_start_idx - 2)
        hi = min(f_n, f_start_idx + 3)
        nearby = field_df[[date_col, rate_col]].iloc[lo:hi].copy()
        nearby[date_col] = nearby[date_col].dt.strftime("%Y-%m-%d")
        nearby.index = range(lo, hi); nearby.index.name = "idx"
        sb.caption("📋 Points around current selection:")
        sb.dataframe(nearby, use_container_width=True)

    elif f_start_mode == "Exact Date Picker":
        f_date_labels  = f_dates.dt.strftime("%Y-%m-%d").tolist()
        f_picked_label = sb.selectbox("Pick exact date", f_date_labels,
                                      index=st.session_state.f_start_slider,
                                      key="f_date_pick")
        f_start_idx = f_date_labels.index(f_picked_label)
        st.session_state.f_start_slider = f_start_idx

    else:
        f_manual = sb.text_input("Date (YYYY-MM-DD)",
                                 value=str(f_dates.iloc[0].date()),
                                 key="f_manual_date")
        try:
            f_ts = pd.Timestamp(f_manual)
            f_start_idx = int((f_dates - f_ts).abs().argmin())
            st.session_state.f_start_slider = f_start_idx
        except Exception:
            sb.error("Invalid date — use YYYY-MM-DD")
            f_start_idx = 0

    sb.info(
        f"**Date:** {f_dates.iloc[f_start_idx].date()}  \n"
        f"**Field rate:** {f_actual[f_start_idx]:.1f}  \n"
        f"**Peak at:** {f_dates.iloc[f_peak_idx].date()} ({f_actual[f_peak_idx]:.1f})"
    )

    # ── DCA Parameters ────────────────────────────────────────
    sb.header("📉 DCA Parameters")
    f_fit_mode = sb.radio("Parameter Mode", ["Auto-Fit", "Manual"], horizontal=True, key="f_fit_mode")
    sb.header("📌 Show Models")
    f_show_exp = sb.checkbox("Exponential", True,  key="f_exp")
    f_show_hyp = sb.checkbox("Hyperbolic",  True,  key="f_hyp")
    f_show_har = sb.checkbox("Harmonic",    True,  key="f_har")
    if f_fit_mode == "Auto-Fit":
        _f_model_options = ([m for m, s in [("Exponential", f_show_exp), ("Hyperbolic", f_show_hyp), ("Harmonic", f_show_har)] if s] or ["Hyperbolic"])
        f_fit_target = sb.selectbox("Fit against:", _f_model_options, key="f_fit_target")

    # ── Compute DCA curves ────────────────────────────────────
    f_t_days = (f_dates - f_dates.iloc[f_start_idx]).dt.days.values
    f_t_pos  = np.where(f_t_days >= 0, f_t_days / 365.25, 0)
    f_mask   = f_t_days >= 0

    if f_fit_mode == "Auto-Fit":
        f_qi, f_Di, f_b = fit_dca(f_actual, f_t_pos, f_mask, model=f_fit_target)
        sb.success(f"✅ qi={f_qi:.1f} | Di={f_Di:.4f}/yr | b={f_b:.3f}")
    else:
        f_qi = sb.number_input("Initial Rate (qi)", value=round(float(f_actual[f_start_idx]), 2), key=f"f_qi_{f_start_idx}")
        f_Di = sb.slider("Decline Rate (Di, /year)", 0.001, 2.0, 0.3, key="f_Di")
        f_b  = sb.slider("Decline Exponent (b)",     0.01,  1.0, 0.5, key="f_b")

    f_exp_c = exponential(f_qi, f_Di, f_t_pos)
    f_hyp_c = hyperbolic(f_qi, f_Di, f_b, f_t_pos)
    f_har_c = harmonic(f_qi, f_Di, f_t_pos)

    # ── Header ────────────────────────────────────────────────
    # Build subtitle tag showing active filters
    _filter_tags = []
    if status_col and "f_status_filter" in st.session_state and st.session_state.f_status_filter != "All":
        _filter_tags.append(f"Status: {st.session_state.f_status_filter}")
    if type_col and "f_type_filter" in st.session_state and st.session_state.f_type_filter != "All":
        _filter_tags.append(f"Type: {st.session_state.f_type_filter}")
    _filter_str = f"  •  🔍 {' | '.join(_filter_tags)}" if _filter_tags else ""

    st.subheader(f"🗺️ Field: {selected_field}  —  {len(wells_in_field)} well(s){_filter_str}")
    with st.expander(f"Wells in this field ({len(wells_in_field)})", expanded=False):
        st.write(", ".join(str(w) for w in wells_in_field))

    # ── Chart ─────────────────────────────────────────────────
    st.subheader("📈 Field Production + Decline Curves")
    fig_f = go.Figure()

    fig_f.add_trace(go.Scatter(
        x=f_dates, y=f_actual,
        mode="lines+markers", name="Field Actual",
        line=dict(color="#00c8ff", width=3),
        marker=dict(size=5, opacity=0.6),
        fill="tozeroy", fillcolor="rgba(0,200,255,0.07)",
        hovertemplate="<b>Actual</b> %{x|%Y-%m-%d}: %{y:,.1f}<extra></extra>",
    ))

    f_d2 = f_dates[f_mask]
    if f_show_exp:
        fig_f.add_trace(go.Scatter(
            x=f_d2, y=f_exp_c[f_mask], mode="lines", name="Exponential",
            line=dict(color="orange", width=2, dash="dash"),
        ))
    if f_show_hyp:
        fig_f.add_trace(go.Scatter(
            x=f_d2, y=f_hyp_c[f_mask], mode="lines", name="Hyperbolic",
            line=dict(color="limegreen", width=2, dash="dash"),
        ))
    if f_show_har:
        fig_f.add_trace(go.Scatter(
            x=f_d2, y=f_har_c[f_mask], mode="lines", name="Harmonic",
            line=dict(color="red", width=2, dash="dash"),
        ))

    fig_f.add_trace(go.Scatter(
        x=[f_dates.iloc[f_peak_idx]], y=[f_actual[f_peak_idx]],
        mode="markers+text", name="Peak",
        marker=dict(size=13, color="white", symbol="triangle-up",
                    line=dict(color="gray", width=1)),
        text=[f"  Peak {f_actual[f_peak_idx]:,.0f}"],
        textposition="top right", textfont=dict(color="white", size=11),
    ))

    f_y_min, f_y_max = float(np.nanmin(f_actual)), float(np.nanmax(f_actual))
    fig_f.add_trace(go.Scatter(
        x=[f_dates.iloc[f_start_idx], f_dates.iloc[f_start_idx]],
        y=[f_y_min, f_y_max],
        mode="lines+text", name="DCA Start",
        line=dict(color="yellow", width=2, dash="dot"),
        text=["", f" qi={f_qi:.0f}"],
        textposition="top right", textfont=dict(color="yellow", size=12),
    ))
    fig_f.add_trace(go.Scatter(
        x=[f_dates.iloc[f_start_idx]], y=[f_qi],
        mode="markers+text", name="Start ★",
        marker=dict(size=14, color="yellow", symbol="star"),
        text=[f"  {f_dates.iloc[f_start_idx].strftime('%b %Y')} | {f_qi:.0f}"],
        textposition="middle right", textfont=dict(color="yellow", size=11),
    ))

    fig_f.update_layout(
        xaxis_title="Date",
        yaxis_title=f"Total Field Rate ({rate_col})",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=540, template="plotly_dark", hovermode="x unified",
    )
    st.plotly_chart(fig_f, use_container_width=True)

    # ── RMSE ──────────────────────────────────────────────────
    st.subheader("📊 Model Performance (RMSE) — Field")
    f_results = []
    f_seg = f_actual[f_mask]
    if f_show_exp: f_results.append(("Exponential", rmse(f_seg, f_exp_c[f_mask])))
    if f_show_hyp: f_results.append(("Hyperbolic",  rmse(f_seg, f_hyp_c[f_mask])))
    if f_show_har: f_results.append(("Harmonic",    rmse(f_seg, f_har_c[f_mask])))

    if f_results:
        f_mdf = pd.DataFrame(f_results, columns=["Model", "RMSE"])
        st.dataframe(f_mdf)
        f_best = f_mdf.loc[f_mdf.RMSE.idxmin(), "Model"]
        st.success(f"🏆 Best Fit: {f_best}")

    # ── Quick stats ───────────────────────────────────────────
    st.subheader("📊 Field Statistics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Peak Rate",    f"{f_actual.max():,.1f}")
    c2.metric("Avg Rate",     f"{f_actual.mean():,.1f}")
    c3.metric("Total Volume", f"{f_actual.sum():,.1f}")
    c4.metric("Data Points",  f_n)

    # ── Download ──────────────────────────────────────────────
    st.subheader("⬇️ Download Field DCA Data")

    f_curves_map = {}
    if f_show_exp: f_curves_map["Exponential"] = f_exp_c
    if f_show_hyp: f_curves_map["Hyperbolic"]  = f_hyp_c
    if f_show_har: f_curves_map["Harmonic"]    = f_har_c

    if not f_curves_map:
        st.warning("Select at least one model above.")
        st.stop()

    f_chosen_curve = st.radio(
        "**Step 1 — Select curve to download:**",
        list(f_curves_map.keys()), horizontal=True, key="f_dl_curve",
    )

    f_out = field_df[[date_col, rate_col]].copy()
    f_out.insert(0, "Field", selected_field)
    f_out["DCA"]  = np.where(f_mask, np.round(f_curves_map[f_chosen_curve], 4), np.nan)
    f_out["Type"] = np.where(f_mask, f_chosen_curve, "")

    with st.expander("Preview data to be downloaded"):
        st.dataframe(f_out.head(20))

    st.download_button(
        label=f"⬇️ Download {selected_field} — {f_chosen_curve} DCA",
        data=to_excel_bytes(f_out),
        file_name=f"{selected_field}_{f_chosen_curve}_DCA.xlsx",
    )

    st.stop()


# ══════════════════════════════════════════════════════════════
#  WELL VIEW
# ══════════════════════════════════════════════════════════════
sb.markdown("---")
sb.header("🛢️ Well Selection")

# ── NEW: Well Status & Type filters (Well View) ───────────────
well_pool = df.copy()

if status_col:
    status_vals_w   = sorted(well_pool[status_col].dropna().unique().tolist())
    status_filter_w = sb.selectbox(
        "🟢 Well Status",
        ["All"] + status_vals_w,
        key="w_status_filter",
    )
    if status_filter_w != "All":
        well_pool = well_pool[well_pool[status_col] == status_filter_w]

if type_col:
    type_vals_w   = sorted(well_pool[type_col].dropna().unique().tolist())
    type_filter_w = sb.selectbox(
        "🔵 Well Type",
        ["All"] + type_vals_w,
        key="w_type_filter",
    )
    if type_filter_w != "All":
        well_pool = well_pool[well_pool[type_col] == type_filter_w]
# ──────────────────────────────────────────────────────────────

available_wells = well_pool[well_col].dropna().unique()
if len(available_wells) == 0:
    st.warning("No wells match the selected Status / Type filters.")
    st.stop()

selected_well = sb.selectbox("Select Well", available_wells)

filtered = well_pool[well_pool[well_col] == selected_well].sort_values(date_col).reset_index(drop=True)
n      = len(filtered)
actual = filtered[rate_col].values
dates  = filtered[date_col]

if "last_well" not in st.session_state or st.session_state.last_well != selected_well:
    st.session_state.start_slider = 0
    st.session_state.last_well    = selected_well

# ─────────────────────────────────────────
# Sidebar — DCA Start Point
# ─────────────────────────────────────────
sb.header("📍 DCA Start Point")
start_mode = sb.radio("Mode:", ["Slider + Peak Finder", "Exact Date Picker", "Manual Input"],
                      horizontal=False)

peak_idx = int(np.argmax(actual))

if start_mode == "Slider + Peak Finder":
    if sb.button("📈 Jump to Peak Rate"):
        st.session_state.start_slider = peak_idx
    start_idx = sb.slider(
        "Drag to select start index",
        min_value=0, max_value=n - 2,
        key="start_slider",
    )
    lo = max(0, start_idx - 2)
    hi = min(n, start_idx + 3)
    nearby = filtered[[date_col, rate_col]].iloc[lo:hi].copy()
    nearby[date_col] = nearby[date_col].dt.strftime("%Y-%m-%d")
    nearby.index = range(lo, hi); nearby.index.name = "idx"
    sb.caption("📋 Points around current selection:")
    sb.dataframe(nearby, use_container_width=True)

elif start_mode == "Exact Date Picker":
    date_labels  = dates.dt.strftime("%Y-%m-%d").tolist()
    picked_label = sb.selectbox("Pick exact date", date_labels,
                                index=st.session_state.start_slider)
    start_idx = date_labels.index(picked_label)
    st.session_state.start_slider = start_idx

else:
    manual_date_str = sb.text_input("Date (YYYY-MM-DD)", value=str(dates.iloc[0].date()))
    try:
        manual_ts = pd.Timestamp(manual_date_str)
        start_idx = int((dates - manual_ts).abs().argmin())
        st.session_state.start_slider = start_idx
    except Exception:
        sb.error("Invalid date — use YYYY-MM-DD")
        start_idx = 0

sb.info(f"**Date:** {dates.iloc[start_idx].date()}  \n"
        f"**Actual rate:** {actual[start_idx]:.1f}  \n"
        f"**Peak is at:** {dates.iloc[peak_idx].date()} ({actual[peak_idx]:.1f})")

# ─────────────────────────────────────────
# Sidebar — DCA Parameters
# ─────────────────────────────────────────
sb.header("📉 DCA Parameters")
fit_mode = sb.radio("Parameter Mode", ["Auto-Fit", "Manual"], horizontal=True)
sb.header("📌 Show Models")
show_exp = sb.checkbox("Exponential", True)
show_hyp = sb.checkbox("Hyperbolic",  True)
show_har = sb.checkbox("Harmonic",    True)
if fit_mode == "Auto-Fit":
    _model_options = ([m for m, s in [("Exponential", show_exp), ("Hyperbolic", show_hyp), ("Harmonic", show_har)] if s] or ["Hyperbolic"])
    fit_target = sb.selectbox("Fit against:", _model_options)

# ─────────────────────────────────────────
# Compute curves
# ─────────────────────────────────────────
t_days = (dates - dates.iloc[start_idx]).dt.days.values
t_pos  = np.where(t_days >= 0, t_days / 365.25, 0)
mask   = t_days >= 0

if fit_mode == "Auto-Fit":
    qi, Di, b = fit_dca(actual, t_pos, mask, model=fit_target)
    sb.success(f"✅ qi={qi:.1f} | Di={Di:.4f}/yr | b={b:.3f}")
else:
    qi = sb.number_input("Initial Rate (qi)", value=round(float(actual[start_idx]), 2), key=f"qi_{start_idx}")
    Di = sb.slider("Decline Rate (Di, /year)", 0.001, 2.0, 0.3)
    b  = sb.slider("Decline Exponent (b)",     0.01,  1.0, 0.5)

exp_c = exponential(qi, Di, t_pos)
hyp_c = hyperbolic(qi, Di, b, t_pos)
har_c = harmonic(qi, Di, t_pos)

# ─────────────────────────────────────────
# Plot
# ─────────────────────────────────────────
# Build filter tag for well title
_w_tags = []
if status_col and "w_status_filter" in st.session_state and st.session_state.w_status_filter != "All":
    _w_tags.append(f"Status: {st.session_state.w_status_filter}")
if type_col and "w_type_filter" in st.session_state and st.session_state.w_type_filter != "All":
    _w_tags.append(f"Type: {st.session_state.w_type_filter}")
_w_filter_str = f"  •  🔍 {' | '.join(_w_tags)}" if _w_tags else ""

st.subheader(f"📈 Well: {selected_well}{_w_filter_str}")

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=dates, y=actual, mode="lines+markers", name="Actual",
    line=dict(color="#1f77b4", width=3), marker=dict(size=5, opacity=0.6),
    hovertemplate="<b>Actual</b> %{x|%Y-%m-%d}: %{y:.1f}<extra></extra>",
))

d2 = dates[mask]
if show_exp: fig.add_trace(go.Scatter(x=d2, y=exp_c[mask], mode="lines", name="Exponential", line=dict(color="orange",    width=2, dash="dash")))
if show_hyp: fig.add_trace(go.Scatter(x=d2, y=hyp_c[mask], mode="lines", name="Hyperbolic",  line=dict(color="limegreen", width=2, dash="dash")))
if show_har: fig.add_trace(go.Scatter(x=d2, y=har_c[mask], mode="lines", name="Harmonic",    line=dict(color="red",       width=2, dash="dash")))

fig.add_trace(go.Scatter(
    x=[dates.iloc[peak_idx]], y=[actual[peak_idx]],
    mode="markers+text", name="Peak",
    marker=dict(size=13, color="white", symbol="triangle-up",
                line=dict(color="gray", width=1)),
    text=[f"  Peak {actual[peak_idx]:.0f}"],
    textposition="top right", textfont=dict(color="white", size=11),
    showlegend=True,
))

y_min, y_max = float(np.nanmin(actual)), float(np.nanmax(actual))
fig.add_trace(go.Scatter(
    x=[dates.iloc[start_idx], dates.iloc[start_idx]], y=[y_min, y_max],
    mode="lines+text", name="DCA Start",
    line=dict(color="yellow", width=2, dash="dot"),
    text=["", f" qi={qi:.0f}"],
    textposition="top right", textfont=dict(color="yellow", size=12),
))
fig.add_trace(go.Scatter(
    x=[dates.iloc[start_idx]], y=[qi],
    mode="markers+text", name="Start ★",
    marker=dict(size=14, color="yellow", symbol="star"),
    text=[f"  {dates.iloc[start_idx].strftime('%b %Y')} | {qi:.0f}"],
    textposition="middle right", textfont=dict(color="yellow", size=11),
))

fig.update_layout(
    xaxis_title="Date", yaxis_title="Production Rate",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    height=530, template="plotly_dark", hovermode="x unified",
)
st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────
# RMSE
# ─────────────────────────────────────────
st.subheader("📊 Model Performance (RMSE)")
results = []
seg = actual[mask]
if show_exp: results.append(("Exponential", rmse(seg, exp_c[mask])))
if show_hyp: results.append(("Hyperbolic",  rmse(seg, hyp_c[mask])))
if show_har: results.append(("Harmonic",    rmse(seg, har_c[mask])))

best_model = None
if results:
    mdf = pd.DataFrame(results, columns=["Model", "RMSE"])
    st.dataframe(mdf)
    best_model = mdf.loc[mdf.RMSE.idxmin(), "Model"]
    st.success(f"🏆 Best Fit: {best_model}")

# ─────────────────────────────────────────
# Build stacked output
# ─────────────────────────────────────────
base_cols = filtered[[well_col, date_col, rate_col]].copy()

def build_stacked(name, curve):
    row = base_cols.copy()
    row["DCA"]  = np.where(mask, np.round(curve, 4), np.nan)
    row["Type"] = np.where(mask, name, "")
    return row

curves_map = {}
if show_exp: curves_map["Exponential"] = exp_c
if show_hyp: curves_map["Hyperbolic"]  = hyp_c
if show_har: curves_map["Harmonic"]    = har_c

# ─────────────────────────────────────────
# Download section
# ─────────────────────────────────────────
st.subheader("⬇️ Download DCA Data")

if not curves_map:
    st.warning("Select at least one model above.")
    st.stop()

curve_options = list(curves_map.keys())
chosen_curve  = st.radio("**Step 1 — Select curve to download:**",
                          curve_options, horizontal=True)

chosen_df = build_stacked(chosen_curve, curves_map[chosen_curve])

st.markdown("**Step 2 — Download mode:**")

already_in_combined = selected_well in st.session_state.downloaded_wells

if already_in_combined:
    st.warning(
        f"⚠️ **{selected_well}** is already in your combined file. "
        f"You can only download it individually this time."
    )
    dl_mode = "Individual"
elif st.session_state.combined_df.empty:
    dl_mode = "Individual"
    st.info("💡 This will be your first download. Future wells can be combined with it.")
else:
    already_list = ", ".join(st.session_state.downloaded_wells)
    dl_mode = st.radio(
        f"Combined includes: **{already_list}**",
        ["Individual", "Add to combined file"],
        horizontal=True,
    )

with st.expander("Preview data to be downloaded"):
    st.dataframe(chosen_df.head(20))

fname = make_dl_name(st.session_state.dl_count)

if dl_mode == "Individual":
    dl_data  = chosen_df
    btn_text = f"⬇️ Download {selected_well} — {chosen_curve}  ({fname})"
else:
    dl_data  = pd.concat([st.session_state.combined_df, chosen_df], ignore_index=True)
    btn_text = (f"⬇️ Download Combined "
                f"({', '.join(st.session_state.downloaded_wells + [selected_well])})  ({fname})")

if st.download_button(btn_text, data=to_excel_bytes(dl_data), file_name=fname):
    if dl_mode != "Individual":
        st.session_state.combined_df = dl_data.copy()
    if selected_well not in st.session_state.downloaded_wells:
        st.session_state.combined_df = pd.concat(
            [st.session_state.combined_df, chosen_df], ignore_index=True
        ) if not st.session_state.combined_df.empty else chosen_df.copy()
        st.session_state.downloaded_wells.append(selected_well)
    st.session_state.dl_count += 1

if st.session_state.downloaded_wells:
    st.caption(
        f"📁 Combined history: **{', '.join(st.session_state.downloaded_wells)}**  |  "
        f"Next filename: **{make_dl_name(st.session_state.dl_count)}**"
    )

if st.button("🗑️ Reset all download history"):
    st.session_state.combined_df      = pd.DataFrame()
    st.session_state.downloaded_wells = []
    st.session_state.dl_count         = 0
    st.rerun()