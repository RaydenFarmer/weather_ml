# weather_ml

Curated ML repo containing only the final tuned V2 storm model artifact and the code path used to train it.

Short project description: AI to predict storms within 75 km and a 1-3 hour time range.

## What This Repo Keeps

Code used for the final V2 training path:

- `severe_pipeline.py`
- `build_gulfsouth_v2_dataset.py`
- `prefetch_mrms_cache.py`
- `run_mrms_prefetch_chunked.py`
- `run_mrms_chunked.py`
- `run_nwp_chunked.py`
- `train_production_aligned_v2.py`
- `tune_production_aligned_v2_policy.py`
- `test_close_on_arrival_strategy.py`

Final tuned V2 model artifact:

- `artifacts/severe_pipeline/run_production_aligned_v2_r75_w1_3_policy_tuned/surface_plus_nwp_dbz_production_model_alert_tuned_balanced.joblib`

## What This Repo Excludes

Everything else from the larger local research workspace is intentionally excluded for cleanliness:

- older experiments
- intermediate datasets
- caches
- other model artifacts
- nested frontend/backend repos

## Final Model Summary

This saved model is the best tuned V2 candidate from the project:

- target radius: `75 km`
- lead window: `1-3 hours`
- storm threshold of interest: `>=45 dBZ`
- model family: continuous future-dBZ regression with alert-policy tuning

## Notes

- This repo is a cleaned subset of the original `weather_ml` workspace.
- It is meant to show the final V2 training path cleanly, not the entire research history.
