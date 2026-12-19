 Predictive Maintenance ML

A portfolio-ready ML workflow estimating whether industrial equipment may experience a **simulated failure within 24 hours**, based on recent operating telemetry.

> **Safety note:** all data is synthetic. This project is educational only and is not validated for real factory, maintenance, or safety decisions.

## Included
- 4,000 reproducible synthetic observations and a small scoring sample.
- Logistic Regression and Random Forest model comparison.
- Stratified holdout evaluation: precision, recall, F1, F2, ROC-AUC, average precision and confusion matrix counts.
- Reusable inference pipeline, CSV scoring command, feature-importance report and automated tests.
- `.github/copilot-instructions.md` with project-specific Copilot guidance.

## Features
`temperature_c`, `vibration_mm_s`, `pressure_bar`, `motor_current_a`, `operating_hours`, `load_pct`, `maintenance_days_ago`, `machine_age_years`.

Target: `failure_within_24h` (1 = simulated failure, 0 = no simulated failure).

## Windows PowerShell
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.train
python -m src.predict --input data/sample_new_observations.csv --output reports/sample_predictions.csv
pytest -q
```

Training generates model comparison, metrics, test predictions, feature importance and a local model file in `reports/`. Accuracy alone is misleading for rare events; inspect recall, precision, F2 and average precision. Risk labels use illustrative thresholds, not calibrated operating thresholds.

For real deployment, use representative timestamped telemetry, machine-level/time-based validation, calibration, drift monitoring, engineering review and safety-approved thresholds.

## GitHub publishing
Create an empty repository named `predictive-maintenance-ml`:
```powershell
git init
git add .
git commit -m "Add predictive maintenance ML project"
git branch -M main
git remote add origin https://github.com/purushothamv-dev/predictive-maintenance-ml.git
git push -u origin main
```
If Git reports an object-format mismatch, initialize the local repository using the format configured for that remote.
