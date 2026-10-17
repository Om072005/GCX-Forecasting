# LSTM-v2 serving path

Everything a running system needs between a meter feed and a number a stakeholder can read.

**All outputs are in kWh.** The production head is *trained* on kWh per kWp — that is what lets
a roof size the model never saw work without retraining — but `src/units.py` converts to kWh at
every output boundary, and no per-kWp value ever leaves the package. Evaluation reports are in
kWh too.

---

## 1. Module map

| Module | Role |
|---|---|
| `src/physics.py` | Solar geometry, clear-sky GHI, plane-of-array, cell temperature, cloud→irradiance |
| `src/feature_math.py` | Lag/rolling/same-hour, forecast aggregates, cyclic encodings, energy flows, targets |
| `src/calendar_features.py` | `is_peak_hours` / `is_weekend` / `is_holiday`, recovered from the training data |
| `src/weather.py` | Live providers (Open-Meteo, Google) emitting training column names |
| `src/live_features.py` | Meter feed + profile + weather → one model-ready window |
| `src/units.py` | per-kWp → kWh, and the consumer-production guard |
| `src/user_store.py` | Fleet id → profile, performance ratio and a live-consistent meter history |
| `src/predict.py` | Checkpoint loading, contract verification, per-user forecast, per-head routing, CLI |
| `src/provider_parity.py` | Rebuilds weather features as Google would, to measure the cost |
| `src/evaluate.py` | Per-split metrics and skill, in kWh |
| `src/serve.py` | FastAPI layer; loads models once |

`physics.py` and `feature_math.py` are imported by **both** `tools/build_training_dataset.py`
and the serving path. That is the point: a lag or a transposition computed differently at
serving than at training produces a confident wrong number and no error.

---

## 2. Quick start

```bash
# once the models are trained -- one command, live Open-Meteo weather, nothing to prepare
python -m src.predict --user USR_P_M014                # day-ahead
python -m src.predict --user USR_P_M014 --kind all     # day, week and month

pip install fastapi uvicorn
python -m uvicorn src.serve:app --port 8000
curl localhost:8000/health
```

`--user` is any id in the training fleet (246 users). The CLI resolves the profile from
`src/user_store.py` and builds the 240/336 h meter history itself, because the fleet's real
readings end 2024-12-31 and no live provider reaches that far back:

* **generation** is recomputed from the past 14 days of real Open-Meteo weather through the same
  plane-of-array chain the dataset builder used, scaled by the roof's own *performance ratio*
  (actual / clean-physics generation, measured from its dataset history). Measured 2026-10-09
  against the dataset: annual totals within 1%, daily error 4-7% (WAPE).
* **consumption** is the user's own load from the same calendar weeks of the dataset, shifted
  by whole 52 weeks so weekdays line up.
* **panel orientation**, which the training CSV does not store, is recovered per roof from the
  stored plane-of-array irradiance (75/75 exact against the builder's input profiles).

The first call streams the training CSV once (~30 s) into `data/serving/`; later calls take
~5 s for all three horizons. The store rebuilds itself whenever the training CSV changes.

This replaces the old `--from-dataset` and `--readings/--profile` + `export_user_feed.py`
flows. The export shifted December 2024 readings onto current weather, which inflated solar
history ~1.46x and made the three horizons disagree (2.02 / 3.42 / 3.56 kWh/kWp/day for one
roof); the reconstruction above gives 4.26 / 4.46 / 4.09. Real meter feeds go through the HTTP
API, which still takes `profile` + `readings` from the caller.

### What comes back

The forecast, and nothing else:

```json
{ "user_id": "USR_P_M001", "horizon": "week", "horizon_hours": 168,
  "anchor": "2024-12-24 23:00:00",
  "period_start": "2024-12-25 00:00:00", "period_end": "2024-12-31 23:00:00",
  "consumption_kwh": 66.721, "production_kwh": 139.658,
  "is_prosumer": true, "unit": "kWh" }
```

Naive baselines and true values are deliberately absent — a response should be unambiguous
about which number to act on. `src.evaluate` reports baseline MAE and skill per head across the
whole test split. A live forecast can never carry `actual_*`: the period has not
happened yet.

---

## 3. History requirement — enforced, not advisory

A window is not the whole requirement: `lag_168h` reaches 168 hours back from the *oldest* row
in it. So the real need is `window + 168` hours of **gap-free** readings.

| Model | Window | Readings required | Forecast covers |
|---|---|---|---|
| `day` | 72 h | **240 h (10 days)** | next 24 h |
| `week` | 168 h | **336 h (14 days)** | next 168 h |
| `month` | 168 h | **336 h (14 days)** | next 720 h |

Short history, or any hole inside the span, raises `InsufficientHistory` and the API returns
**422**. This is deliberate. v1's failure mode was that missing features became 0, so too little
history produced a confident forecast built on zero-filled lags rather than an error.

The forecast is anchored to the **last observed reading**, not to wall-clock now: it covers
`anchor + 1h` through `anchor + horizon`. A feed that is hours behind logs a warning and
forecasts from where its data actually ends.

---

## 4. Profile fields

```json
{
  "user_id": "USR_P_M001", "user_type": "PROSUMER",
  "latitude": 19.0760, "longitude": 72.8777,
  "household_size": 4, "sanctioned_load_kw": 5.0,
  "base_consumption_kwh": 8.4, "tariff_rate_inr": 6.5,
  "connection_type": "Residential", "tariff_category": "LT-1A",
  "discom": "Adani Electricity",
  "panel_capacity_kw": 5.0, "panel_tilt_deg": 20.0,
  "inverter_capacity_kw": 5.0, "battery_storage_kwh": 5.0,
  "panel_orientation": "South"
}
```

Categorical values must come from the training vocabulary (`config.CATEGORICAL_VOCABULARY`):

| Field | Accepted |
|---|---|
| `user_type` | `CONSUMER`, `PROSUMER` |
| `connection_type` | `Commercial`, `Residential` |
| `tariff_category` | `LT-1A`, `LT-1B`, `LT-2`, `LT-2A` |
| `discom` | `Adani Electricity`, `BEST`, `MSEDCL`, `Tata Power` |
| `panel_orientation` | `South`, `South-West`, `South-East` |

The encoder uses `handle_unknown="ignore"`, so an unrecognised value is encoded as all zeros
and the forecast still returns — quieter and worse, rather than an error. Validate at your
boundary if callers can send anything else.

A `CONSUMER` needs no panel fields; production is returned as `0.0` by definition.

---

## 5. Weather providers

Set `WEATHER_PROVIDER` to `open-meteo` (default), `google-hybrid`, or `google`.

### `open-meteo` — recommended, and measurably so

Returns GHI, DNI and DHI natively, serves past and future hours from one call, needs no key,
and is **the same source the training data was built from** (ERA5 archive, identical variable
names). Highest parity available, and the accuracy table in §5.1 is what it costs you: nothing.

> **Irradiance is month-calibrated since 2026-08-18.** `OpenMeteoProvider` applies
> `physics.MONTHLY_IRRADIANCE_CALIBRATION` (August 0.55, June/July ~0.70, ~1.0 Nov–Feb) to
> GHI/DNI/DHI, matching what the training builder has always done. Before this it did not, and
> live monsoon irradiance arrived **~1.8× brighter than training** — day and week production ran
> ~27% high as a result. `GoogleWeatherProvider` is deliberately exempt; its reconstruction
> already targets the calibrated scale. Full evidence and the measured effect: **CHANGELOG.md**.
> Pass `OpenMeteoProvider(calibrate=False)` to reproduce the old behaviour.

### `google-hybrid` — use this if Google must be the forecast source

Past hours from an archive (Open-Meteo, or pass `history_frame` to use your own stored
observations); forward hours from Google. Splitting the span is not a workaround, it is the only
arrangement that covers it — see the two limits below.

### `google` — matches the field names, cannot fill a window alone

Requires `GOOGLE_WEATHER_API_KEY` in the environment.

1. **No irradiance.** Google returns cloud cover and nothing optical, but three model features
   need GHI/DNI/DHI. `weather.py` reconstructs them from clear-sky physics attenuated by cloud
   cover (Kasten-Czeplak, locally refitted) and split via Erbs. This is the single weakest link
   in the serving path — quantified in §5.1.
2. **24 hours of history.** The window needs up to 336 past hours of weather. Google cannot
   supply that and the provider raises rather than silently padding. Use `google-hybrid`.

`hours:lookup` returns at most 24 entries per page, so a 168 h forecast is seven paged requests
chained by `nextPageToken`. `_fetch_all_hours` does that and warns if the horizon comes back
short — a short forecast leaves the `fcst_*_168h` features NaN, and `_verify_window` rejects it
rather than let `build_matrix` turn those into "the next week will be pitch dark".

**Known train/serve mismatch with any provider.** Four of the fourteen weather fields were
*derived* when the training data was built, because the ERA5 archive does not carry them:
`precip_probability_pct`, `thunderstorm_probability_pct`, `uv_index`, `visibility_km`. A live
API reports genuine values for these. The columns line up; the distributions do not, exactly.

### 5.1 What the Google substitution costs — measured, not assumed

`src/provider_parity.py` rebuilds every irradiance-derived feature exactly as the Google path
would, leaves the targets untouched, and re-scores the test split. Run it yourself:

```bash
python -m src.evaluate --splits test                          # archive weather
python -m src.evaluate --splits test --weather-source google  # Google-shaped weather
```

Test-split accuracy, and skill against the naive baseline:

| Head | Archive (Open-Meteo) | Google-derived | Verdict under Google |
|---|---|---|---|
| `cons_day` | 96.87% / skill +0.340 | 96.68% / +0.300 | fine |
| `prod_day` | 97.28% / skill +0.603 | **87.00% / −0.899** | **loses to a one-liner** |
| `cons_week` | 97.30% / skill +0.072 | 97.02% / −0.023 | marginal either way |
| `prod_week` | 96.62% / skill +0.526 | 92.72% / −0.019 | **skill gone** |
| `cons_month` | 98.15% / skill +0.649 | 98.15% / +0.649 | unaffected |
| `prod_month` | 95.94% / skill +0.437 | 96.14% / +0.465 | unaffected |

Cause, from the same run's input-error table: reconstructed GHI is ~28% WAPE off the archive
values and DNI ~41%. Cloud cover percentage simply does not determine irradiance.

Read the pattern rather than the individual numbers. **Consumption barely cares** — weather is a
weak driver of household load. **Month production barely cares** — past ~10 days it already rests
on clear-sky climatology, so degrading the weather input changes little. **Day and week
production are where solar forecasting actually lives, and that is exactly what breaks.**

Forecast-lead error, by contrast, costs almost nothing (`--realistic-forecasts`: 0.03–0.4
accuracy points), because the models were trained with `FORECAST_NOISE` injected. The models are
robust to an *imperfect* forecast. They are not robust to a *reconstructed input feature*.

---

## 6. Horizon honesty

| Horizon | What actually drives it |
|---|---|
| `day` (24 h) | Real weather forecast throughout |
| `week` (168 h) | Real weather forecast throughout |
| `month` (720 h) | Weather forecast for ~10 days, then **clear-sky climatology** |

No forecast provider reaches 720 hours. Past roughly day 10 the month horizon rests on solar
geometry — which is exactly computable for any future date — plus the user's own consumption
history. Say this out loud rather than letting anyone assume a weather-driven 30-day number.

**No hourly shape.** Every head returns a cumulative total over its horizon. A 720 h total says
nothing about which day peaks. A load curve needs a different model.

---

## 6.0 Two models serve `week`

`week` production comes from a **separate specialist checkpoint**
(`energy_prediction_model_v2_week_prod.pt`, 33,698 params); consumption comes from the main model
(163,522 params). The heads want opposite capacity — production is noisy and weather-driven,
consumption over 168 h is near-deterministic — and one network could not serve both without
trading one for the other.

Adopted 2026-08-09: monsoon production 83.95% -> 85.53% (August **80.81% -> 85.75%**), consumption
unchanged to the last decimal. README section 14.4 has the full numbers.

**Opt-in by file existence.** Delete the specialist checkpoint and every path silently falls back
to the main model's production head — no config change needed. `day` and `month` have no
specialist and are unaffected. `evaluate` routes identically, so reported metrics describe what
serving returns, and the report JSON carries `"production_specialist": true|false`.

**Treat any `week` number as approximate.** Its optimum is sensitive to data-loading order: the
same config reached val 0.029998 in one run and 0.033988 in another. Expect variation across
retrains.

## 6.1 `cons_week` loses to the naive baseline — know this before you quote it

Measured 2026-08-09 across all 100,800 scored windows (`evaluate --by-month`), the week
**consumption** head is beaten by `predict.naive_baseline` — "last 168 h summed":

| Month | model MAE | baseline MAE | winner |
|---|---|---|---|
| 2024-07 | 1.519 | **0.870** | baseline |
| 2024-08 | 1.760 | **1.133** | baseline |
| 2024-09 | 1.613 | **1.222** | baseline |
| 2024-10 | 1.707 | **1.643** | baseline |
| 2024-11 | **1.727** | 1.999 | model |
| 2024-12 | **2.646** | 3.496 | model |
| **all** | **1.6773** | **1.3968** | **baseline, by 16.7%** |

It reports 97%+ accuracy throughout, which is exactly why accuracy alone is not enough — a 168 h
consumption total is close to deterministic (base load × 168; weather barely moves it), so
persistence is a very strong competitor.

**Not yet changed in code, deliberately.** The two months the model wins are dry-season, and
December–June are unmeasured (see README §2.5), so the 16.7% edge may narrow across a full year.
To serve the baseline for this one head instead, the change is local to
`predict.predict_from_window`: compute `naive_baseline(kind, window)[0]` and use it in place of
`consumption_kwh` when `kind == "week"`. Decide it on full-year evidence, not on these five
months.

The other five heads all beat their baselines on test.

## 7. Guards that must never be removed

1. **Feature-order contract** (`predict.verify_feature_contract`) — a checkpoint stores the
   84 feature names it was trained on. Reorder a feature-creation line and every checkpoint
   silently consumes misaligned inputs. No crash, just wrong numbers.
2. **History length** (`live_features.validate_readings`) — see §3.
3. **Consumer production** (`units.apply_consumer_guard`) — the loss masks consumer rows out of
   the *gradient*; it puts nothing meaningful in the *weights*. The network still emits a number
   for a household with no panels and that number is undefined. v1 once reported a consumer
   generating 94.959 kWh. The guard does not travel with the checkpoint.

---

## 8. Known gaps

- **Holiday calendar past 2024.** Movable holidays (Holi, Eid, Diwali, Ganesh Chaturthi) cannot
  be computed from a rule. `calendar_features.py` has the exact 2023–24 dates from the training
  data and fixed-date holidays beyond that, and warns when it falls back. Point
  `ENERGY_HOLIDAY_FILE` at a JSON array of `YYYY-MM-DD` to supply the rest.
- **Irradiance-less providers cost real accuracy** (§5.1) and the fix is not more physics. If
  Google is contractually required, **retrain on Google-shaped features**: run the builder with
  `provider_parity.apply_google_weather` applied, and the models learn the reconstruction's
  biases instead of being surprised by them. A consistent transform is something a network can
  absorb; that is why month production is already unaffected. Budget ~74 min of training and a
  second set of checkpoints, and keep the archive-trained ones for Open-Meteo serving.
- **The cloud→GHI curve is seasonal.** `CLOUD_ATTENUATION_A/B` are a single global pair fitted on
  the train split. The residual bias flips sign across splits (+1.5 / +83 / −21 W/m²), so a
  season- or elevation-dependent curve would do better. Only worth building if an irradiance-less
  provider is unavoidable.
- **Google reports sea-level pressure; training used surface pressure.** `_flatten_google_hour`
  reads `airPressure.meanSeaLevelMillibars`, but the training data carries ERA5 `surface_pressure`.
  At Pune (560 m) that is **944.65 hPa measured vs ~1010 reported — a ~66 hPa error**, and it sits
  inside `WEATHER_TRAINING_RANGE` so nothing clamps or warns. Mumbai is at sea level and
  unaffected; inland sites are not. Google path only. See CHANGELOG.md, 2026-08-18 audit.
- **Forward forecast hours are unvalidated against training.** The forecast endpoint's *past*
  hours are reanalysis backfill and match the archive exactly (ratio 1.000). The genuinely forward
  hours are model output and may carry a different monsoon bias — and they drive `fcst_ghi_mean_*`,
  the strongest single input to the production head. Measure before quoting long-lead solar.
- **No missing-data machinery.** Gaps are rejected, not repaired. Real DISCOM feeds will have
  dropouts and meter resets; that is the first thing to build next.
- **No caching.** Every request fetches weather. Localities repeat heavily — a short-TTL cache
  keyed on rounded lat/lon would cut most calls.
- **No auth, no rate limiting** on the FastAPI layer.
- **Unseen users untested.** All users appear in all three splits, so cold-start accuracy is
  unmeasured rather than merely poor.
- **Training data ends 2024-12-31.** Serving "today" relies on the user's own recent window,
  which is sound, but expect to be asked about the gap.
