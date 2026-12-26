# Aviation Capacity & Terminal Flow Analytics

Senior Data Analytics & AI Portfolio Case Study for **Passenger Flow, D15 On-Time Performance (OTP) & Terminal Capacity Monitoring**.

## Architecture
- **Pipeline (`passenger_flow_pipeline.ipynb`)**: Schema standardization, data-quality auditing, reference joins, SLA bucketing (`D15` / critical delays), and Parquet export (`data/processed/`).
- **Executive Dashboard (`app.py`)**: Light-theme Streamlit UI with KPI cards, Day × Hour flow heatmap, capacity threshold overlay, root-cause diagnostics, hub bottleneck summary, and pipeline audit tab.

## Quickstart (Local)
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```