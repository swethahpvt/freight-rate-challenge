# Freight Rate Prediction Challenge

Predict the posted rate of 12,000 freight loads (`data/validation.csv`) from 48,000 labeled loads
(`data/train_test.csv`), plus the fixed December lane chart. See `Freight_Rate_ML_Assessment.pdf` for the brief.

## Run

```bash
python -m pip install -r requirements.txt
python train_predict.py                      # CV + final fit + predictions (~2 min)
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

`python train_predict.py --skip-cv` skips the forward-chaining validation and just refits and predicts.

Outputs
- `validation_predictions.csv` - `load_id,predicted_rate` (12,000 rows)
- `data/december_chart_inputs.csv` - `predicted_rate` filled for the 31 fixed December rows
- `scorer_results/candidate_december.png` - chart produced by the provided `score.py`
- `outputs/cv_results.csv`, `outputs/cv_summary.csv`, `outputs/feature_importance.csv`

## Approach (short)

- **Split:** validation is out-of-time (Nov-Dec) while development data is Jan-Oct, so I validate with
  forward-chaining time folds (train on earlier months, test on later months) - never random K-fold.
- **Cleaning:** negative weights -> absolute value, missing weight/market_index handled (flag + daily-level fill),
  ~1.4% corrupted labels (rate 3-5x too high or ~0.2-0.4x too low) removed from training with a robust first-pass model.
- **Model:** LightGBM on `log(posted_rate)`, 3-seed average. Features: log distance, great-circle distance,
  road/straight-line ratio, weight (+ flags), equipment, city coordinates, daily market level, load market index, quote signal.
  No raw date/month features (the test period is outside the training period).
- **December chart:** the December file lacks `market_index` and `quote_signal`; they are filled from the
  per-date mean/median in `validation.csv` (features only, never labels) and coordinates from a city lookup.
