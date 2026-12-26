# Aviation Capacity & Terminal Flow Analytics

End-to-end data analytics and interactive monitoring portfolio case study covering **passenger flow, D-SLA On-Time Performance (OTP), departure delay diagnostics, and terminal capacity bottlenecks**.

👉 **Live Dashboard (for Recruiters & Hiring Managers):** [aviation-capacity-analytics-dridu8v8zjpis2un47bzay.streamlit.app](https://aviation-capacity-analytics-dridu8v8zjpis2un47bzay.streamlit.app)

---

## Executive Highlights

- **Interactive Operations Controls:** Filter by origin hub (`ATL`, `ORD`, `DFW`, etc.), airline, time range, flight status, SLA threshold (`D-standard`), critical delay threshold, and hourly terminal capacity limit
- **Executive KPI Layer:** Tracks filtered flights, On-Time Performance (%), average departure delay, SLA violations, and passenger volume / proxy capacity
- **Multi-Tab Analytical Views:**
  1. **Terminal Capacity & Peak Flows:** Day × hour flow heatmap, passenger load vs. capacity threshold, and hub bottleneck summary
  2. **SLA & Delay Diagnostics:** SLA bucket distribution and delay root-cause breakdown
  3. **Route & Airline Analysis:** Top carriers and origin-to-destination corridors
  4. **Data Quality & Pipeline Audit:** Active dataset source, row/column counts, data types, missingness (`null_pct`), and cardinality.
---

## Architecture & Data Strategy

- **Pipeline Notebook:** `passenger_flow_pipeline.ipynb` (feature engineering, schema normalization, and export preparation)
- **Dashboard App:** `app.py` (Streamlit UI with dynamic column mapping, resilient time-feature derivation, and light executive styling)
- **Theme Configuration:** `.streamlit/config.toml` (light theme contrast and layout consistency)
- **Cloud-Safe Fallback Strategy:**
  - **Local full run:** `data/processed/flights_enriched.parquet`
  - **Streamlit Community Cloud:** `data/processed/flights_demo.parquet` (compact tracked slice to respect memory limits while keeping the live demo fast)

---

## Repository Structure

```text
aviation-capacity-analytics/
├── .streamlit/
│   └── config.toml
├── data/
│   └── processed/
│       └── flights_demo.parquet      # Tracked demo fallback (raw/full exports ignored)
├── app.py                            # Streamlit dashboard application
├── passenger_flow_pipeline.ipynb     # Data preparation & enrichment pipeline
├── requirements.txt                  # Python dependencies
├── .gitignore
└── README.md
