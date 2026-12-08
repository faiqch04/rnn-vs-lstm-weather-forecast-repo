# Dataset — Lahore Daily Weather (2024-01-01 to 2026-12-06)

## What is the task?
Predict **tomorrow's maximum temperature** (`temp_max`) in Lahore, Pakistan,
using the **previous 14 days** of weather.

## Where did the data come from?
- Source: **Open-Meteo Archive API** — a free public weather archive, no API key needed.
- Website: https://open-meteo.com/ (archive API: `archive-api.open-meteo.com`)
- Place: Lahore — latitude 31.52, longitude 74.36, timezone Asia/Karachi.
- The data is a reanalysis/model-based archive, not a personal weather station.

## How was it gathered?
One API call (run on 2026-12-07), saved as `data/raw_openmeteo_response.json`:

```
https://archive-api.open-meteo.com/v1/archive
  ?latitude=31.52&longitude=74.36
  &start_date=2024-01-01&end_date=2026-12-06
  &daily=temperature_2m_max,temperature_2m_min,precipitation_sum
  &timezone=Asia%2FKarachi
```

The clean file `data/lahore_daily_weather_2024_2026.csv` was built from that
response with a small Python script (no rows were added or changed by hand).

## How was it prepared?
- Columns: `date`, `temp_max`, `temp_min`, `temp_mean`, `precipitation`.
- `temp_mean` = (temp_max + temp_min) / 2, made by us from the two given columns.
- `precipitation` is the daily rain total in mm (`precipitation_sum` from the API).
- Missing values: **none**. The API returned all 1,071 days with no nulls.
- Missing dates: **none**. Every day from 2024-01-01 to 2026-12-06 is present
  (checked with a date-by-date scan: 0 gaps).
- Total rows: **1,071** (2024-01-01 to 2026-12-06).
- For the models, the 4 columns were normalised (mean 0, standard deviation 1)
  using **only the training part** — the validation and test parts were never
  used to compute the mean or standard deviation.

## The split (chronological — time order kept, no shuffling)
Because this is time-series data, the split is by date, not random:

| Part | Dates | Days | 14-day windows |
|---|---|---|---|
| Train (first 70%) | 2024-01-01 – 2026-01-18 | 749 | 735 |
| Validation (next 15%) | 2026-01-19 – 2026-06-27 | 160 | 146 |
| Test (last 15%) | 2026-06-28 – 2026-12-06 | 162 | 148 |

Both models (RNN and LSTM) use the **same** split and the **same** 14-day
windows, so the comparison on the test set is fair.

## Files
- `data/raw_openmeteo_response.json` — the exact API answer, unchanged.
- `data/lahore_daily_weather_2024_2026.csv` — the clean dataset used for training.
- `train.py` — the script that builds the windows, trains both models and
  writes the results (run it again with `python3 train.py` to reproduce everything).
