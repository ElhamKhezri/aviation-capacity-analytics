# ==============================================================================
# Passenger Flow & Terminal Capacity Dashboard (Streamlit - Executive Edition)
# Zweck: Visualisiert Flugverkehr, Pünktlichkeit (D-SLA), Routen/Airlines sowie
#        Datenqualität auf Basis von Parquet-Exporten aus der Pipeline.
# Datenquellen:
#   1. Lokal bevorzugt: data/processed/flights_enriched.parquet (Vollstand)
#   2. Cloud-Fallback: data/processed/flights_demo.parquet (kompakter Slice)
# ==============================================================================

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Basis-Konfiguration der Seite (muss der erste Streamlit-Befehl im Skript sein).
st.set_page_config(
    page_title="Aviation Capacity & Terminal Flow Analytics",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------------------
# Styling (CSS)
# Hinweis: Streamlit rendert Widgets teils mit eigenen Schatten/Themes.
# Mit !important erzwingen wir klare Kontraste für Header, KPIs, Tabs und Tags.
# ------------------------------------------------------------------------------
st.markdown(
    """
    <style>
        /* Gesamter App-Hintergrund im hellen Executive-Look */
        .stApp {
            background-color: #F4F6F9;
            color: #0F233C;
        }

        /* Linke Sidebar in Dunkelblau */
        [data-testid="stSidebar"] {
            background-color: #0F233C;
        }
        [data-testid="stSidebar"] * {
            color: #E5E7EB !important;
        }

        /* Multiselect-Tags (sowohl in Sidebar als auch ggf. im Hauptbereich) */
        span[data-baseweb="tag"] {
            background-color: #1E3A5F !important;
            border: 1px solid #3B6291 !important;
            color: #FFFFFF !important;
        }
        span[data-baseweb="tag"] span {
            color: #FFFFFF !important;
        }

        /* Tabs: inaktive Tabs gut lesbar dunkelgrau, aktiver Tab tiefblau */
        button[data-baseweb="tab"],
        button[data-baseweb="tab"] p {
            color: #334155 !important;
            opacity: 1 !important;
            font-weight: 600 !important;
        }
        button[data-baseweb="tab"]:hover,
        button[data-baseweb="tab"]:hover p {
            color: #0F233C !important;
        }
        button[data-baseweb="tab"][aria-selected="true"],
        button[data-baseweb="tab"][aria-selected="true"] p {
            color: #0F233C !important;
            font-weight: 800 !important;
        }
        [data-testid="stTabs"] [data-baseweb="tab-highlight"] {
            background-color: #0F233C !important;
            height: 3px !important;
        }
        [data-testid="stTabs"] [data-baseweb="tab-border"] {
            background-color: #CBD5E1 !important;
        }

        /* Kopfbereich */
        .header-bar {
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 12px;
            padding: 18px 24px;
            margin-bottom: 16px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
        }
        .header-title {
            font-size: 1.55rem;
            font-weight: 800;
            color: #0F233C;
            margin: 0;
            letter-spacing: -0.02em;
        }
        .header-sub {
            font-size: 0.9rem;
            color: #4B5563;
            margin: 2px 0 0 0;
        }
        .status-pill {
            background: #ECFDF5;
            color: #065F46;
            border: 1px solid #A7F3D0;
            padding: 6px 12px;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
        }

        /* KPI-Karten */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 12px;
            padding: 16px 18px;
            box-shadow: 0 1px 2px rgba(15, 35, 60, 0.04);
        }
        .kpi-label {
            font-size: 0.82rem;
            color: #4B5563;
            font-weight: 600;
            margin-bottom: 6px;
        }
        .kpi-value {
            font-size: 1.85rem;
            font-weight: 800;
            color: #0F233C;
            line-height: 1.15;
        }
        .kpi-badge-ok {
            display: inline-block;
            margin-top: 8px;
            background: #ECFDF5;
            color: #047857;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 3px 8px;
            border-radius: 6px;
        }
        .kpi-badge-warn {
            display: inline-block;
            margin-top: 8px;
            background: #FEF2F2;
            color: #991B1B;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 3px 8px;
            border-radius: 6px;
        }
        .kpi-badge-neutral {
            display: inline-block;
            margin-top: 8px;
            background: #EFF6FF;
            color: #1E3A8A;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 3px 8px;
            border-radius: 6px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------------------
# Pfade & Datenladen
# ------------------------------------------------------------------------------
# PROJECT_ROOT zeigt immer auf den Ordner, in dem app.py liegt (auch in der Cloud).
PROJECT_ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
FLIGHTS_PATH = PROJECT_ROOT / "data" / "processed" / "flights_enriched.parquet"
DEMO_FLIGHTS_PATH = PROJECT_ROOT / "data" / "processed" / "flights_demo.parquet"
DAILY_PATH = PROJECT_ROOT / "data" / "processed" / "daily_airport_kpis.parquet"


@st.cache_data(show_spinner="Lade Parquet-Daten...")
def load_data(
    flights_path: Path, daily_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame | None, str]:
    """
    Lädt die Flugdaten aus Parquet.
    Nutzt lokal den vollen Export (flights_enriched.parquet) und fällt auf
    Streamlit Cloud automatisch auf flights_demo.parquet zurück.
    Gibt zusätzlich den Namen der verwendeten Quelle für die Fehlersuche zurück.
    """
    if flights_path.exists():
        source = flights_path
    elif DEMO_FLIGHTS_PATH.exists():
        source = DEMO_FLIGHTS_PATH
    else:
        # Klare Meldung statt unleserlichem FileNotFoundError im Cloud-Browser.
        st.warning(
            "Kein Parquet-Export gefunden. Bitte `data/processed/flights_demo.parquet` "
            "committen oder im Notebook `flights_enriched.parquet` erzeugen."
        )
        st.stop()

    df = pd.read_parquet(source)
    daily = pd.read_parquet(daily_path) if daily_path.exists() else None
    return df, daily, source.name


def pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Gibt den ersten existierenden Spaltennamen aus einer Kandidatenliste zurück."""
    for c in candidates:
        if c in df.columns:
            return c
    return None


def derive_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalisiert Datum, Abflugstunde, Wochentag, Airline und Passagierzahl,
    damit das Dashboard mit unterschiedlichen Schema-Varianten robust läuft.
    """
    out = df.copy()

    # 1. Datum parsen
    date_col = pick_col(out, ["flight_date", "date", "fl_date", "scheduled_departure"])
    dt = (
        pd.to_datetime(out[date_col], errors="coerce")
        if date_col
        else pd.Series(pd.NaT, index=out.index)
    )

    # 2. Abflugstunde (0-23) ermitteln
    hour_col = pick_col(out, ["dep_hour", "sched_dep_hour", "hour"])
    if hour_col:
        hour = pd.to_numeric(out[hour_col], errors="coerce").clip(0, 23)
    else:
        hhmm_col = pick_col(
            out, ["crs_dep_time", "scheduled_departure_time", "dep_time", "sched_time"]
        )
        if hhmm_col:
            s = out[hhmm_col].astype(str).str.extract(r"(\d{1,4})")[0].str.zfill(4)
            hour = pd.to_numeric(s.str[:2], errors="coerce").clip(0, 23)
        elif dt.notna().any():
            hour = dt.dt.hour
        else:
            hour = pd.Series(np.nan, index=out.index)

    out["_date"] = dt
    out["_hour"] = hour

    # 3. Wochentag in fester Reihenfolge (Montag -> Sonntag)
    dow_col = pick_col(out, ["day_of_week", "dayofweek", "weekday"])
    order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    if dt.notna().any():
        out["_dow"] = pd.Categorical(dt.dt.day_name(), categories=order, ordered=True)
    elif dow_col:
        mapping = {
            1: "Monday",
            2: "Tuesday",
            3: "Wednesday",
            4: "Thursday",
            5: "Friday",
            6: "Saturday",
            7: "Sunday",
            0: "Sunday",
        }
        vals = pd.to_numeric(out[dow_col], errors="coerce").map(mapping)
        out["_dow"] = pd.Categorical(vals, categories=order, ordered=True)
    else:
        out["_dow"] = pd.Categorical([np.nan] * len(out))

    # 4. Airline-Label mit Fallback auf Carrier-Code
    airline_col = pick_col(
        out, ["airline_name", "airline", "op_unique_carrier", "reporting_airline", "carrier"]
    )
    fallback_al = pick_col(
        out, ["op_unique_carrier", "reporting_airline", "carrier", "airline"]
    )
    if airline_col and out[airline_col].notna().any():
        out["_airline"] = out[airline_col].astype(str)
    elif fallback_al and out[fallback_al].notna().any():
        out["_airline"] = out[fallback_al].astype(str)
    else:
        out["_airline"] = "Unknown"

    # 5. Passagiervolumen (echt oder Proxy aus Sitzplätzen / Default)
    pax_col = pick_col(out, ["passengers", "pax", "est_passengers"])
    if pax_col:
        out["_pax"] = pd.to_numeric(out[pax_col], errors="coerce").fillna(0)
        out["_pax_is_proxy"] = False
    else:
        seats_col = pick_col(out, ["seats", "capacity"])
        if seats_col:
            out["_pax"] = pd.to_numeric(out[seats_col], errors="coerce").fillna(150) * 0.82
        else:
            out["_pax"] = 145.0
        out["_pax_is_proxy"] = True

    return out


def style_fig(fig: go.Figure, height: int = 360) -> go.Figure:
    """Erzwingt ein helles Plotly-Layout, damit Charts nicht dunkel kippen."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F233C"),
        height=height,
        margin=dict(l=10, r=10, t=24, b=10),
    )
    return fig


# Daten laden und aufbereiten
flights_raw, daily_stats, active_source_name = load_data(FLIGHTS_PATH, DAILY_PATH)
flights = derive_time_features(flights_raw)

# Relevante Spaltennamen dynamisch bestimmen
origin_col = pick_col(
    flights, ["origin", "origin_airport", "src", "source_airport", "airport_code"]
)
dest_col = pick_col(flights, ["dest", "destination", "dst", "dest_airport"])
delay_col = pick_col(flights, ["dep_delay_min", "dep_delay", "departure_delay"])

# ------------------------------------------------------------------------------
# Sidebar: Operations Controls (Filter & Schwellenwerte)
# ------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## Operations Controls")

    if origin_col:
        origins_all = sorted(flights[origin_col].dropna().astype(str).unique().tolist())
        default_hubs = [
            h for h in ["ATL", "ORD", "DFW", "DEN", "LAX", "SFO", "AUS"] if h in origins_all
        ][:4]
        selected_origins = st.multiselect(
            "Airport Hub (Origin)", options=origins_all, default=default_hubs
        )
    else:
        selected_origins = []

    airlines_all = sorted(flights["_airline"].dropna().unique().tolist())
    selected_airlines = st.multiselect("Airlines", options=airlines_all[:200], default=[])

    sla_threshold = st.slider(
        "SLA Threshold (D-Standard, Min.)", min_value=5, max_value=30, value=15, step=5
    )
    crit_threshold = st.slider(
        "Critical Delay Threshold (Min.)", min_value=30, max_value=120, value=45, step=5
    )

    if flights["_date"].notna().any():
        min_d, max_d = flights["_date"].min().date(), flights["_date"].max().date()
        date_range = st.date_input(
            "Time Range", value=(min_d, max_d), min_value=min_d, max_value=max_d
        )
    else:
        date_range = None

    flight_status = st.radio(
        "Flight Status",
        options=["Operated (Excl. Cancelled)", "All Flights", "Cancelled Only"],
        index=0,
    )

    cap_limit = st.number_input(
        "Terminal Capacity Limit (pax/hr)",
        min_value=1000,
        max_value=100000,
        value=12500,
        step=500,
    )

    st.markdown("---")
    st.caption(f"Quelle: `{active_source_name}`")

# ------------------------------------------------------------------------------
# Filter auf den Arbeits-DataFrame `f` anwenden
# ------------------------------------------------------------------------------
f = flights.copy()
if origin_col and selected_origins:
    f = f[f[origin_col].astype(str).isin(selected_origins)]
if selected_airlines:
    f = f[f["_airline"].isin(selected_airlines)]
if (
    date_range
    and isinstance(date_range, (list, tuple))
    and len(date_range) == 2
    and f["_date"].notna().any()
):
    start_d, end_d = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    f = f[(f["_date"] >= start_d) & (f["_date"] <= end_d)]

if "is_cancelled" in f.columns:
    if flight_status == "Operated (Excl. Cancelled)":
        f = f[~f["is_cancelled"]]
    elif flight_status == "Cancelled Only":
        f = f[f["is_cancelled"]]

# ------------------------------------------------------------------------------
# Header-Leiste
# ------------------------------------------------------------------------------
st.markdown(
    """
    <div class="header-bar">
        <div>
            <div class="header-title">✈️ AVIATION CAPACITY &amp; TERMINAL FLOW ANALYTICS</div>
            <div class="header-sub">Senior Data Analyst Portfolio Case Study · Airport Operations, D-SLA &amp; Peak Capacity Monitoring</div>
        </div>
        <div class="status-pill">● Pipeline Verified · Parquet Data Lakehouse</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------------------
# KPI-Berechnung & 5 Karten
# ------------------------------------------------------------------------------
total_flights = len(f)
delays = (
    pd.to_numeric(f[delay_col], errors="coerce").dropna()
    if (delay_col and total_flights)
    else pd.Series(dtype=float)
)
otp_rate = float((delays <= sla_threshold).mean() * 100) if len(delays) else 0.0
avg_delay = float(delays.mean()) if len(delays) else 0.0
crit_rate = float((delays > crit_threshold).mean() * 100) if len(delays) else 0.0
crit_cnt = int((delays > crit_threshold).sum()) if len(delays) else 0
pax_total = float(f["_pax"].sum()) if total_flights else 0.0
pax_label = (
    "Est. Passenger Volume (Proxy)"
    if (total_flights and f["_pax_is_proxy"].all())
    else "Passenger Volume"
)

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">Total Flights (Filtered)</div><div class="kpi-value">{total_flights:,}</div><div class="kpi-badge-neutral">{active_source_name}</div></div>""",
        unsafe_allow_html=True,
    )
with k2:
    badge = "kpi-badge-ok" if otp_rate >= 85 else "kpi-badge-warn"
    st.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">On-Time Performance (D{sla_threshold})</div><div class="kpi-value">{otp_rate:.1f}%</div><div class="{badge}">Target 85.0%</div></div>""",
        unsafe_allow_html=True,
    )
with k3:
    badge = "kpi-badge-ok" if avg_delay <= 15 else "kpi-badge-warn"
    st.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">Avg. Departure Delay</div><div class="kpi-value">{avg_delay:.1f} min</div><div class="{badge}">Target &le; 15 min</div></div>""",
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">SLA Violations (&gt;{crit_threshold} min)</div><div class="kpi-value">{crit_rate:.1f}%</div><div class="kpi-badge-warn">{crit_cnt:,} Flights</div></div>""",
        unsafe_allow_html=True,
    )
with k5:
    pax_fmt = f"{pax_total/1e6:.1f}M" if pax_total >= 1e6 else f"{pax_total:,.0f}"
    st.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">{pax_label}</div><div class="kpi-value">{pax_fmt}</div><div class="kpi-badge-neutral">Capacity Tracked</div></div>""",
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# Tabs (4 Analysebereiche)
# ------------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "Terminal Capacity & Peak Flows",
    "SLA & Delay Diagnostics",
    "Route & Airline Analysis",
    "Data Quality & Pipeline Audit",
])

with tab1:
    c_left, c_right = st.columns([1.25, 1])

    with c_left:
        with st.container(border=True):
            st.subheader("Hourly Flight & Passenger Flow Heatmap (Day × Hour)")
            hm_df = f.dropna(subset=["_dow", "_hour"]).copy()
            if len(hm_df):
                pivot_hm = hm_df.pivot_table(
                    index="_dow",
                    columns="_hour",
                    values="_pax",
                    aggfunc="sum",
                    observed=False,
                ).fillna(0)
                fig_hm = px.imshow(
                    pivot_hm,
                    aspect="auto",
                    color_continuous_scale="YlOrRd",
                    labels={"x": "Hour of Day", "y": "Day of Week", "color": "Pax"},
                )
                style_fig(fig_hm, height=360)
                st.plotly_chart(fig_hm, use_container_width=True)
            else:
                st.info("Keine Datum-/Zeitspalten für die Heatmap erkannt.")

    with c_right:
        with st.container(border=True):
            st.subheader("Passenger Load vs. Terminal Capacity Limit")
            hr_df = (
                f.dropna(subset=["_hour"])
                .groupby("_hour", as_index=False)["_pax"]
                .sum()
                .sort_values("_hour")
            )
            if len(hr_df):
                fig_cap = go.Figure()
                fig_cap.add_trace(
                    go.Scatter(
                        x=hr_df["_hour"],
                        y=hr_df["_pax"],
                        mode="lines+markers",
                        name="Hourly Load",
                        line=dict(color="#0F233C", width=2.5),
                    )
                )
                fig_cap.add_hline(
                    y=cap_limit,
                    line_dash="dash",
                    line_color="#B91C1C",
                    annotation_text=f"Limit: {cap_limit:,} pax/hr",
                )
                fig_cap.update_xaxes(title_text="Hour of Day")
                fig_cap.update_yaxes(title_text="Passengers")
                style_fig(fig_cap, height=360)
                st.plotly_chart(fig_cap, use_container_width=True)
            else:
                st.info("Keine Stundenwerte verfügbar.")

    if origin_col:
        with st.container(border=True):
            st.subheader("Critical Hub Bottleneck Summary")
            hub_tbl = (
                f.groupby(origin_col, dropna=False)
                .agg(
                    Scheduled_Flights=(origin_col, "size"),
                    Avg_Delay_Min=(delay_col, "mean") if delay_col else (origin_col, "size"),
                    OTP_Pct=(
                        delay_col,
                        lambda s: float(
                            (pd.to_numeric(s, errors="coerce") <= sla_threshold).mean() * 100
                        ),
                    )
                    if delay_col
                    else (origin_col, "size"),
                    Est_Pax=("_pax", "sum"),
                )
                .reset_index()
                .sort_values("Scheduled_Flights", ascending=False)
                .head(15)
            )
            if delay_col:
                hub_tbl["Avg_Delay_Min"] = hub_tbl["Avg_Delay_Min"].round(1)
                hub_tbl["OTP_Pct"] = hub_tbl["OTP_Pct"].round(1)
            hub_tbl["Est_Pax"] = hub_tbl["Est_Pax"].round(0).astype(int)
            st.dataframe(hub_tbl, use_container_width=True, hide_index=True)

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("SLA Bucket Distribution")
            if "sla_bucket" in f.columns:
                b_df = f["sla_bucket"].value_counts().reset_index()
                b_df.columns = ["sla_bucket", "flights"]
                fig_b = px.bar(b_df, x="sla_bucket", y="flights", color="sla_bucket")
                style_fig(fig_b, height=340)
                fig_b.update_layout(showlegend=False)
                st.plotly_chart(fig_b, use_container_width=True)
            else:
                st.info("Keine Spalte `sla_bucket` im Export vorhanden.")

    with c2:
        with st.container(border=True):
            st.subheader("Root Cause Breakdown (Delay Columns)")
            cause_cols = [
                c
                for c in [
                    "carrier_delay",
                    "weather_delay",
                    "nas_delay",
                    "security_delay",
                    "late_aircraft_delay",
                ]
                if c in f.columns
            ]
            if cause_cols:
                means = (
                    f[cause_cols]
                    .apply(pd.to_numeric, errors="coerce")
                    .mean()
                    .fillna(0)
                    .sort_values(ascending=True)
                )
                fig_c = px.bar(
                    x=means.values,
                    y=means.index,
                    orientation="h",
                    labels={"x": "Avg Delay (min)", "y": "Cause"},
                )
                style_fig(fig_c, height=340)
                st.plotly_chart(fig_c, use_container_width=True)
            else:
                st.info(
                    "Keine Ursachen-Spalten (carrier_delay, late_aircraft_delay etc.) im Export vorhanden."
                )

with tab3:
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Top Airlines by Flight Volume")
            al_df = f["_airline"].value_counts().head(15).reset_index()
            al_df.columns = ["airline", "flights"]
            fig_al = px.bar(al_df, x="flights", y="airline", orientation="h")
            style_fig(fig_al, height=360)
            st.plotly_chart(fig_al, use_container_width=True)

    with c2:
        with st.container(border=True):
            st.subheader("Top Routes (Origin → Dest)")
            if origin_col and dest_col:
                rt = (
                    (f[origin_col].astype(str) + " → " + f[dest_col].astype(str))
                    .value_counts()
                    .head(15)
                    .reset_index()
                )
                rt.columns = ["route", "flights"]
                fig_rt = px.bar(rt, x="flights", y="route", orientation="h")
                style_fig(fig_rt, height=360)
                st.plotly_chart(fig_rt, use_container_width=True)
            else:
                st.info("Keine Destination-Spalte gefunden.")

with tab4:
    with st.container(border=True):
        st.subheader("Pipeline & Schema Audit")
        st.write(
            f"Active file: **`{active_source_name}`** · "
            f"Rows: **{len(flights_raw):,}** · Columns: **{flights_raw.shape[1]}**"
        )
        audit_df = pd.DataFrame(
            {
                "dtype": flights_raw.dtypes.astype(str),
                "null_pct": (flights_raw.isna().mean() * 100).round(2),
                "unique": flights_raw.nunique(dropna=True),
            }
        ).sort_values("null_pct", ascending=False)
        st.dataframe(audit_df, use_container_width=True)


