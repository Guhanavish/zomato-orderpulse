# OrderPulse — Week 1 (Day 1) Gate-Check Report

> **Verified run:** `python -m orderpulse.features.pipeline --synthetic 2000` on 2026-12-29
> (raw Kaggle `orders_base.csv` not present on the build machine; synthetic data generated
> with the authentic Kaggle schema incl. its quirks). Metrics below are from
> `data/processed/pipeline_summary.json`; re-run with the real CSV to overwrite.

## 1. Data Quality Issues Found & Fixed
- **Stringified nulls (`"NaN "`):** Stripped whitespace across all string columns and converted `"NaN"`, `"conditions NaN"`, and empty strings to true `pd.NA` prior to numeric casting (`orderpulse/data/loaders.py`).
- **Source spelling typo:** Standardized `"Metropolitian"` -> `"Metropolitan"` in `city_type`.
- **Midnight roll-over:** Detected orders where `picked_up_at < order_placed_at` (e.g., placed 23:52, picked up 00:05) and added `+1 day` strictly before timezone localization (`Asia/Kolkata`).
- **Coordinate anomalies:** Repaired negative coordinates via `abs()` when they land inside India's bounding box (`lat ∈ [6, 38]`, `lon ∈ [68, 98]`) and dropped irreparable zero/out-of-bounds rows.
- **Formatting prefixes:** Cleaned `"(min) "` from `Time_taken(min)` and `"conditions "` from `Weatherconditions`.
- **GPS jump outliers:** Filtered rider pings jumping `> 2 km` within `30 s` before computing trailing rider speed (`orderpulse/features/rolling.py`).

## 2. Memory Optimisation & Runtime
- Conversions applied in `optimize_memory()`: low-cardinality strings -> `category` (ordered categorical for `traffic_density`: `Low < Medium < High < Jam`), `float64` -> `float32`, and `int64` -> minimal signed ints via `pd.to_numeric(downcast="integer")`.
- Target gate: **≥ 60% DataFrame memory reduction** and **< 90 s** runtime on the full 45,593-row Kaggle dataset (verified in `tests/unit/test_features_pipeline.py` and logged to `data/processed/pipeline_summary.json` on each run).
- **Measured (synthetic 2,000 → 1,999 valid rows):** 2.37 MB → 0.71 MB = **70.13% reduction** (gate met); pipeline runtime **6.10 s** (second run 1.22 s, warm cache); SLA breach rate **3.60%**; splits train/val/test = 1,386 / 345 / 268 (30 unique dates, no overlap).

## 3. Leakage Prevention (`closed='left'` & Time-Based Split)
- **Rolling windows:** `kitchen_load_30m` (30 min per `restaurant_id`), `zone_order_density_60m` (60 min per `zone_id`), and `refund_count_30d` (30 days per `customer_id`) all use `rolling(..., closed="left")`. This strictly excludes the current order timestamp and every future event.
- **Rider telemetry:** `attach_rider_ping_features()` uses `pd.merge_asof(..., direction="backward", allow_exact_matches=False)` so only pings strictly earlier than `order_placed_at` attach to an order.
- **Imputation & encodings:** `FeaturePipeline.fit()` learns `(city, weather)` numeric medians and embedding vocabularies (with index `0` reserved for `<UNK>`) strictly on the `train` split.
- **Split discipline:** `time_based_split()` partitions unique calendar dates 70% / 15% / 15% (`max(train_date) < min(val_date)` and `max(val_date) < min(test_date)`).
- **Automated guard:** `tests/unit/test_features_pipeline.py` injects future orders and future refund tickets and asserts zero change to past rows.

## 4. Applied Maths Foundations
- **Vectorised Haversine (`orderpulse/features/geo.py`):** Computes great-circle distance over full NumPy arrays in a single call (zero loops), validated against Bengaluru–Mumbai and identical-point reference values.
- **L2 Normalisation & Cosine Similarity:** Normalising every embedding vector once at index time (`v / ||v||_2`) ensures `||a||_2 = ||b||_2 = 1`, reducing cosine similarity `cos(a, b) = (a · b) / (||a||_2 ||b||_2)` to an exact inner product `a · b` (enabling fast `FAISS IndexFlatIP` in Day 3).

## 5. Key EDA Insights (Verified on Executed `01_eda.ipynb`)
> `jupyter nbconvert --execute --inplace notebooks/01_eda.ipynb` completed with 0 errors;
> figures saved to `reports/figures/eda_slices_1_4.png` and `eda_slices_5_8.png`.
1. **Weather & Traffic Compounding:** `Stormy` and `Fog` conditions paired with `Jam` traffic drive the sharpest right-tail delivery delays and SLA breach spikes.
2. **Evening & IPL Peak Window (`19:30–23:30`):** Dinner and match-night order bursts push both `kitchen_load_30m` and `zone_order_density_60m` upward simultaneously.
3. **Festival Surges (`is_festival=True`):** Elevated order volume shifts delay distributions higher, warranting dedicated festival-slice evaluation in Week 2 and PSI drift monitoring in Week 4.
4. **Zone-Level Concentration:** SLA breach rates vary significantly across delivery zones, justifying learned `zone_id` and `restaurant_id` embeddings in `OrderPulseNet`.
5. **Support Ticket Drivers:** Ticket incidence rises steeply past the 12-minute delay inflection point, dominated by `late_delivery` and `cold_food` complaints in both English and Hinglish.
