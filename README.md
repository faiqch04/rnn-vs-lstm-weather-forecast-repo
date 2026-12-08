# RNN vs LSTM — Predicting Tomorrow's Maximum Temperature in Lahore

A Deep Learning sequence project. A **basic RNN** and an **LSTM** are both built
**from scratch in plain NumPy** (no PyTorch, no TensorFlow, no ready-made model)
and compared fairly on the same held-out test days.

**Student:** Faiq Bin Tariq — Roll No SU92-BSCSM-F23-002
**Program:** BS (Computer Science), Semester 7, Section A
**University:** Superior University Gold Campus Lahore
**Subject:** Deep Learning

## The task

Predict **tomorrow's maximum temperature** (`temp_max`) in Lahore, Pakistan,
from the **previous 14 days** of weather. Each day has 4 features:
`temp_max`, `temp_min`, `temp_mean`, `precipitation`.

## Dataset (collected by me)

- **Source:** Open-Meteo Archive API — a free public weather archive, no API key needed
  (archive-api.open-meteo.com; Lahore: latitude 31.52, longitude 74.36, timezone Asia/Karachi).
- **Gathered:** one API call on 2026-12-07 for 2024-01-01 to 2026-12-06; the exact
  response is saved unchanged as `data/raw_openmeteo_response.json`, and the clean
  CSV was built from it by a small Python script (no rows added or changed by hand).
- **Size:** 1,071 days, **no missing days and no missing values**.
- `temp_mean` = (temp_max + temp_min) / 2, computed from the given columns.
- Full details: [DATASET_README.md](DATASET_README.md).

## Preparation and split

- **Chronological split** (time order kept, no shuffling — no future information is used):
  train 749 days (2024-01-01 – 2026-01-18) → 735 windows;
  validation 160 days (2026-01-19 – 2026-06-27) → 146 windows;
  test 162 days (2026-06-28 – 2026-12-06) → 148 windows.
- Features normalised (mean 0, std 1) using **training-split statistics only**.
- Both models use the **same** split and the **same** 14-day windows.

## The two architectures

| | Basic RNN | LSTM |
|---|---|---|
| Layer | 1 recurrent layer, hidden size 32, tanh | 1 LSTM layer, hidden size 32 (input / forget / candidate / output gates + cell state) |
| Output | Linear layer on the last hidden state | Linear layer on the last hidden state |
| Training | From scratch: hand-written forward pass + backpropagation through time | From scratch: hand-written forward pass + backpropagation through time |
| Shared settings | 50 epochs, Adam (lr 0.01), batch size 64, MSE loss, gradient clipping ±5 | same |

## Results — same 148 held-out test days

| Model | RMSE (°C) | MAE (°C) |
|---|---|---|
| Basic RNN | 1.54 | 1.12 |
| **LSTM** | **1.51** | **1.11** |
| Baseline — "tomorrow = today" (persistence) | 1.48 | 1.08 |
| Baseline — mean of the last 14 days | 2.13 | 1.59 |

The LSTM wins, but only by 0.03 °C RMSE. **Honest note:** both models clearly beat
the 14-day-mean baseline, but neither beats the simple "tomorrow = today" guess —
daily temperature changes slowly, so yesterday's value is already a strong guess.
The models learned the seasonal pattern but not sudden day-to-day jumps (e.g. on
2026-07-12 the real temperature dropped to 32.3 °C while both models predicted
about 35 °C). Full discussion, training curves and example predictions:
[RESULTS.md](RESULTS.md).

## How to reproduce

Requires only Python 3 with `numpy` and `matplotlib`:

```bash
python3 train.py
```

This rebuilds the windows, trains both models from scratch, and rewrites
`models/rnn_weights.npz`, `models/lstm_weights.npz`,
`models/training_curves.png` and `results.json` with the numbers above.

## Files

| File | What it is |
|---|---|
| `train.py` | Full training script (data prep, both from-scratch models, training, evaluation) |
| `data/lahore_daily_weather_2024_2026.csv` | Clean dataset, 1,071 rows |
| `data/raw_openmeteo_response.json` | The exact Open-Meteo API response, unchanged |
| `models/rnn_weights.npz` | Saved RNN weights (Wxh, Whh, bh, Why, by) |
| `models/lstm_weights.npz` | Saved LSTM weights (W, b, Wy, by) |
| `models/training_curves.png` | Train/validation loss per epoch for both models |
| `results.json` | Test metrics, example predictions and training histories (machine-readable) |
| `DATASET_README.md` | How the dataset was gathered and prepared |
| `RESULTS.md` | Results, example predictions, where each model did well / struggled |
