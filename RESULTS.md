# Results — RNN vs LSTM: Predicting Tomorrow's Max Temperature in Lahore

## The task (short)
Predict tomorrow's `temp_max` from the previous 14 days of weather
(temp_max, temp_min, temp_mean, precipitation).
Dataset: 1,071 days of Lahore weather, 2024-01-01 to 2026-12-06 (Open-Meteo archive).
Both models trained from scratch in plain NumPy (no PyTorch/TensorFlow):
hidden size 32, 50 epochs, Adam, batch size 64, same chronological split.

## Test-set results (same 148 held-out days, 2026-06-28 to 2026-12-06)

| Model | RMSE (°C) | MAE (°C) |
|---|---|---|
| Basic RNN | 1.54 | 1.12 |
| LSTM | **1.51** | **1.11** |

Lower is better. The LSTM wins, but only by a very small amount (0.03 °C RMSE).

For honesty, two simple baselines on the same 148 test days:

| Baseline | RMSE (°C) | MAE (°C) |
|---|---|---|
| Tomorrow = today ("persistence") | 1.48 | 1.08 |
| Mean of the last 14 days | 2.13 | 1.59 |

Both models clearly beat the 14-day mean, but neither beats "tomorrow = today".
That is normal for daily temperature: it changes slowly, so yesterday's value
is already a strong guess. The models learned the seasonal pattern, but not
the sudden day-to-day jumps.

## 5 example predictions (test set)

| Date | Actual temp_max | RNN prediction | LSTM prediction |
|---|---|---|---|
| 2026-07-12 | 32.3 °C | 35.4 °C | 35.0 °C |
| 2026-08-18 | 35.2 °C | 33.8 °C | 33.2 °C |
| 2026-09-24 | 32.9 °C | 35.4 °C | 34.2 °C |
| 2026-10-31 | 28.1 °C | 26.9 °C | 27.2 °C |
| 2026-12-06 | 19.8 °C | 17.3 °C | 18.1 °C |

## Training
- Training loss fell fast in the first ~5 epochs and then stayed flat
  (see `models/training_curves.png`).
- Validation loss stopped improving at about 0.11 (normalised MSE) while
  training loss kept falling to about 0.04 — the models memorised the training
  data a little (mild overfitting).
- Both models used the same settings, so the comparison is fair.

## Where each model did well, and where it struggled
- **Both models did well** on normal, steady days — for example 2026-10-31,
  where both predictions were within about 1 °C of the real value.
- **Both struggled on sudden changes.** On 2026-07-12 the real temperature
  dropped to 32.3 °C (probably rain/clouds) but both models predicted about
  35 °C — they followed the warm 14-day trend and missed the drop.
  On 2026-12-06 both predicted too cold (17.3 / 18.1 °C vs 19.8 °C actual).
- **LSTM was slightly better overall** and a little closer on the autumn days
  (2026-09-24 and 2026-12-06), which fits the idea that its memory gates
  handle longer patterns better than a basic RNN. The difference is small,
  so it should not be overstated.
- **Biggest weakness (both models):** they cannot see today's rain or clouds
  coming — precipitation is in the input, but a 14-day window of past weather
  cannot predict a sudden weather change. Adding a weather-forecast input,
  or a longer window, would be the next thing to try.

## Files
- `models/rnn_weights.npz` — saved RNN weights (Wxh, Whh, bh, Why, by).
- `models/lstm_weights.npz` — saved LSTM weights (W, b, Wy, by).
- `models/training_curves.png` — train/validation loss per epoch for both models.
- `train.py` — full training script; run `python3 train.py` to reproduce all numbers.
- `results.json` — the same numbers in machine-readable form.
- `DATASET_README.md` — where the data came from and how it was prepared.
