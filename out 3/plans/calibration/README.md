# Calibration provenance

The submitted calibration JSON was generated from the AR calibration run using:

- Trace: `traces/ic_calib_n1000`
- Plan: `local_2080ti_calib_ar.json`
- Actual run plan: `actual_calibration_plan.json`
- Run directory: `runs/local_2080ti_calib_ar`
- Model: `Qwen3-8B-AWQ`
- GPU budget: 18 GiB
- Rates: 0.25, 0.5, 1.0, and 2.0 requests/s

The generated SLO values are copied as `calibration_2080ti_qwen3-8b-awq.json`.
The trace name is recorded here because the calibration JSON itself contains the SLO and summary statistics but does not embed the trace path.
