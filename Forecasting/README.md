# LSTM-v2 — Per-User Energy Consumption and Solar Generation Forecasting

Three LSTM models forecast a household's **total electricity consumption** and **total solar
generation** over the next 24 hours, 7 days, and 30 days. Every output is in **kWh**.

> **Read this before the numbers.** The energy targets in this dataset are **synthesised by a
> closed-form generator** (`tools/build_training_dataset.py`), not measured at real meters. Only
> the weather is real. The model's inputs include every term in that generator, so the reported
> R² of 0.98–0.999 substantially measures the model's ability to invert a formula it was given
> the ingredients for. See [§2.6](#26-demo-status-the-energy-targets-are-synthetic).

---

## Table of contents

1. [Project overview](#1-project-overview)
2. [Dataset](#2-dataset)
3. [External APIs and live data sources](#3-external-apis-and-live-data-sources)
4. [Features](#4-features)
5. [Target columns](#5-target-columns)
6. [How prediction works](#6-how-prediction-works)
7. [Preprocessing pipeline](#7-preprocessing-pipeline)
8. [Target scaling and inverse transform audit (kWh)](#8-target-scaling-and-inverse-transform-audit-kwh)
9. [Training setup and hyperparameter tuning](#9-training-setup-and-hyperparameter-tuning)
10. [Results](#10-results)
11. [End-to-end workflow](#11-end-to-end-workflow)
12. [Repository structure](#12-repository-structure)
13. [Reproducing this](#13-reproducing-this)
14. [Limitations and next steps](#14-limitations-and-next-steps)
    — including [known issues and why each is hard to fix now](#144-known-issues-and-why-each-one-is-currently-hard-to-fix)
15. [⚠️ Needs confirmation](#15-️-needs-confirmation)

---

## 1. Project overview

An Indian electricity distribution company (DISCOM) knows what each metered household consumed
*yesterday*. It does not know what they will consume, or how much their rooftop solar will
generate, over the coming day, week, or month. This project takes a per-household hourly meter
feed plus a weather forecast for that household's coordinates and returns three cumulative
totals: consumption kWh and solar generation kWh over the next 24 h, 168 h, and 720 h.

**Who uses it and for what decision.** A DISCOM or rooftop-solar aggregator sizing procurement
and net-metering settlement: how much energy must be bought, how much surplus will be fed back,
and what a customer's bill will look like. The 30-day horizon exists because billing cycles are
monthly. The consumer-facing use is an estimated-bill or estimated-export figure.

**Problem type: multivariate time-series regression** — specifically *cumulative-total*
forecasting, not sequence-to-sequence. Each model consumes a fixed window of past hours and emits
**two scalars**, not an hourly curve. That framing is a deliberate constraint of the target
definition (`feature_math.add_targets` sums forward over the horizon), and it matters: a 720-hour
total tells you nothing about which day peaks. Load-shape forecasting would need a different
model. Regression rather than classification because the quantity is continuous kWh, and the
output layer is a plain `nn.Linear` with no activation (`model.py:46`).

---

## 2. Dataset

### 2.1 Source and provenance

The training file is **generated**, not downloaded. `tools/build_training_dataset.py` combines
two sources:

| Component | Source | Real or generated |
|---|---|---|
| Weather (14 fields + irradiance) | **Open-Meteo ERA5 archive**, `https://archive-api.open-meteo.com/v1/archive` | **Real** (reanalysis) |
| Solar geometry, clear-sky GHI, POA, cell temperature | Computed in `src/physics.py` | Deterministic physics |
| Hourly consumption shape | Mean 24-h profile of the shipped users (`consumption_shape`, line 189) | Derived from `data/raw/` |
| `energy_consumed_kwh` for the 100 new users | `synth_consumption()`, line 199 | **Generated (formula + noise)** |
| `solar_generation_kwh` for the 100 new users | PV physics + shading + outage + meter noise, lines 300–322 | **Generated** |
| User profiles (100 new users) | `numpy` RNG, seed 42, lines 160–180 | **Generated** |
| 80 "shipped" users | `data/raw/{consumer_readings,prosumer_readings,user_profiles}.csv` | **Unknown — see [§15](#15-️-needs-confirmation)** |

`data/raw/` is **absent from this tree**, so the dataset cannot be rebuilt here and the
provenance of the 80 shipped users cannot be verified from the code.

**Status confirmed by the project owner (2026-08-08): this is a DEMO dataset, to be replaced by
real metered data, and the end use is COMMERCIAL.** That combination has two consequences, both
addressed below: the synthetic targets are an accepted interim state rather than a defect
([§2.6](#26-demo-status-the-energy-targets-are-synthetic)), and the weather licensing is a live
obligation that is currently unmet ([§3.10](#37-commercial-use-and-licensing--action-required)).

**No `LICENSE`, `NOTICE`, or `ATTRIBUTION` file exists in the repository**, and no attribution
string appears in any source file — despite 53,684,640 ERA5-derived values being committed into
`greencashx_training_dataset.csv`.

### 2.2 Why this dataset

There is no visible rationale in the code for generating rather than sourcing data. The likely
reason is that per-household hourly Indian meter data with matched rooftop-solar output is not
publicly available at this scale, and 80 real users were too few to train a 163,522-parameter
network. **Please confirm.** The design does make one thing explicit: the generator is seeded
(`--seed 42`) and the physics is shared with the serving path (`src/physics.py`), so training and
inference cannot compute irradiance differently.

Alternatives that would avoid the synthetic-target problem: the Pecan Street Dataport (US
residential, real 1-minute meter + PV), UK-DALE, or the Open Power System Data household set.
None cover Indian tariff structures, monsoon irradiance, or DISCOM categories, which is presumably
why they were not used — **not stated in code**.

### 2.3 Size and format

| Property | Value |
|---|---|
| File | `data/training/greencashx_training_dataset.csv` |
| On-disk size | **1,795,840,784 bytes (1.796 GB)**, uncompressed CSV |
| Rows | **3,157,920** |
| Columns | **96** |
| Users | **180** (105 consumers, 75 prosumers) |
| Prosumer panel capacity | 2.0 – 10.0 kW |
| Distinct localities (`area`) | 39 |
| Distinct coordinates | 39 lat/lon pairs, 8 underlying weather series (6 ERA5 zones + Pune + Nagpur) |

Rows per user: 3,157,920 / 180 = **17,544 hours** = 731 days × 24 h.

### 2.4 Time period and granularity

**Hourly**, **2023-01-01 00:00 through 2024-12-31 23:00** (two full years, IST / Asia-Kolkata,
timezone-naive local timestamps throughout).

### 2.5 Split

Assigned in `build_training_dataset.py:348` from `TRAIN_END = 2024-06-30 23:00`, i.e.
**chronological** — correct for time series, and the code does not shuffle.

| Split | Period | Rows | % | Users | Season |
|---|---|---|---|---|---|
| `train` | 2023-01-01 → 2024-06-30 | 2,363,040 | 74.8% | 180 | 18 months, all seasons |
| `validation` | 2024-07-01 → 2024-09-30 | 397,440 | 12.6% | 180 | **monsoon** |
| `test` | 2024-10-01 → 2024-12-31 | 397,440 | 12.6% | 180 | **post-monsoon, dry** |

**This is a problem for interpreting the results, and it is not flagged anywhere in the code.**
Validation is monsoon (cloudy, hard to forecast solar); test is the dry season (clear, easy).
That single fact explains an otherwise baffling result in [§10](#10-results): `prod_week`
accuracy is **83.95% on validation but 96.62% on test**. The test split is the *easier* season, so
**every test number in this README is optimistic relative to a full year.**

Second issue: **all 180 users appear in all three splits.** The split is temporal only, never by
user, so cold-start accuracy on a household the model has never seen is **unmeasured**.

### 2.6 Demo status: the energy targets are synthetic

For the 100 generated users, `energy_consumed_kwh` is (line 199):

```python
base     = daily_total * shape[hours]                      # base_consumption_kwh × learned shape
weekend  = np.where(is_weekend == 1, 1.08, 1.0)
cooling  = 1 + 0.055 * np.maximum(temperature - 28.0, 0)
drift    = 1 + 0.04 * np.sin(2 * np.pi * dayofyear / 365)
noise    = np.exp(rng.normal(0, 0.16, n))
consumption = max(base * weekend * cooling * drift * noise, 0.001)
```

and `solar_generation_kwh` is (lines 300–322):

```python
poa    = plane_of_array(dni, dhi, ghi, elevation, azimuth, tilt, orientation_azimuth)
cell   = cell_temperature(temperature_c, poa, wind_speed_kmh)
derate = 1 + TEMP_COEFF * (cell - 25)                      # TEMP_COEFF = -0.004
dc     = panel_capacity_kw * (poa / 1000) * derate * SYSTEM_LOSS   # SYSTEM_LOSS = 0.90
dc    *= 1 - severity * clip((30 - elevation) / 30, 0, 1)  # shading, Beta(1.5, 8.0)
dc    *= outage_mask(...)                                  # random 4–48 h outages
dc    *= 1 + rng.normal(0, 0.015, n)                       # METER_NOISE_SD
generation = min(max(dc, 0), inverter_capacity_kw)
```

**The model is given `poa_irradiance_w_m2`, `panel_temp_c`, `panel_capacity_kw`,
`temperature_c`, `is_weekend`, and `base_consumption_kwh` as input features.** Those are
*every deterministic term* in both formulas. The learnable residual is only the lognormal noise
(σ=0.16 on consumption), the 1.5% meter noise, the Beta-distributed shading, and the random
outages.

This is why R² is 0.984–0.999 and accuracy is 96–99%. **Those figures largely measure
formula inversion, not forecasting skill.** They will not transfer to real meter data. The
`skill` metric (vs a naive baseline) is more trustworthy because the baseline faces the same
synthetic data — but it too is measured on a generator, not on reality.

### 2.6.1 Migrating to real metered data — what must change

Confirmed as the plan. This is not a drop-in file swap; the following are all keyed to the current
data and must be regenerated or revisited:

| Item | Why it must change |
|---|---|
| All 3 checkpoints | Trained on synthetic targets. **Retrain from scratch** — do not fine-tune. |
| `scaler_v2.pkl`, `target_scaler_v2.pkl` | Fitted on synthetic target distributions |
| `encoder_v2.pkl` + `config.CATEGORICAL_VOCABULARY` | **The silent trap.** The encoder uses `handle_unknown="ignore"`, so a real DISCOM, tariff category, or connection type outside the current 12 one-hot columns encodes as **all zeros with no error** — a quieter, worse forecast, not a crash. Real data will almost certainly have more categories than the 4 DISCOMs and 4 tariff classes here. |
| `config.WEATHER_TRAINING_RANGE` | Recompute from the new CSV, or the clamp guards the wrong bounds |
| `TRAIN_END = 2024-06-30` (`build_training_dataset.py:75`) | Hardcoded. Re-derive from the real period, and **make the test split span a full year** so one easy season cannot flatter the results ([§2.5](#25-split)). |
| `calendar_features.OBSERVED_HOLIDAYS` | Exact dates for 2023–24 only; supply the rest via `ENERGY_HOLIDAY_FILE` |
| `physics.CLOUD_ATTENUATION_A/B` | Fitted on real ERA5 weather, so these survive — but refit if the geography widens |

**Set expectations now, before the numbers are quoted commercially.** The current 96–99% accuracy
and R² of 0.984–0.999 substantially reflect formula inversion. On real meter data — with genuine
appliance switching, occupancy changes, panel soiling, and inverter faults — **expect materially
worse figures**, and expect `skill` (versus the naive baseline) to be the only metric that
transfers. A stakeholder told "97% accurate" today will experience the real model as a regression.

One thing that gets *better*: on real data the physics features (`poa_irradiance_w_m2`,
`panel_temp_c`, `clearness_index`) stop being the generator's own terms handed back to the model
and become genuinely informative predictors. The feature set is sound; it is the **evaluation** that
is currently flattering.

**Quarantine the generator.** `synth_consumption` and the PV synthesis block should be gated behind
an explicit flag or removed once real data lands. In a commercial pipeline, silently mixing
synthetic and measured rows into one training CSV is the kind of error that is very hard to detect
afterwards and impossible to defend.

Other known limitations:

- **Geographically narrow.** Mumbai plus Pune and Nagpur. No other climate zone.
- **Only 8 distinct weather series** for 180 users. Users at one coordinate share weather exactly,
  so effective weather sample size is far below the row count, and errors are correlated within a
  locality.
- **`precip_probability_pct`, `thunderstorm_probability_pct`, `uv_index`, `visibility_km` were
  derived**, not observed — ERA5 does not carry them (`weather.derive_api_columns`). A live API
  reports genuine values. This is a real train/serve distribution mismatch, quantified in
  [§3.5](#35-measured-trainserve-mismatches).
- **Battery is a proxy, not a simulation.** `battery_level_kwh` is a 24-h rolling sum of
  `fed_to_grid_kwh` clipped at capacity — no charge/discharge logic, no round-trip efficiency.

---

## 3. External APIs and live data sources

Three endpoints appear in the code.

| # | Endpoint | Called from | Stage | Key |
|---|---|---|---|---|
| 1 | `https://archive-api.open-meteo.com/v1/archive` | `tools/build_training_dataset.py:58,83` | **Data collection** (build the training CSV) | No |
| 2 | `https://api.open-meteo.com/v1/forecast` | `src/weather.py:43`, `OpenMeteoProvider.hourly` | **Inference** (live serving) | No |
| 3 | `https://weather.googleapis.com/v1/forecast/hours:lookup` | `src/weather.py:44`, `GoogleWeatherProvider` | **Inference** (optional) | **Yes** |

### 3.1 Open-Meteo ERA5 archive — training-data collection

Called once per weather zone to build the dataset. Request (line 83):

```
GET https://archive-api.open-meteo.com/v1/archive
    ?latitude=19.076&longitude=72.8777
    &start_date=2023-01-01&end_date=2024-12-31
    &hourly=shortwave_radiation,direct_normal_irradiance,diffuse_radiation,
            temperature_2m,apparent_temperature,relative_humidity_2m,dew_point_2m,
            cloud_cover,surface_pressure,precipitation,
            wind_speed_10m,wind_gusts_10m,wind_direction_10m,weather_code
    &timezone=Asia/Kolkata
```

14 variables, IST timezone requested explicitly so returned timestamps are local — which matters
because `physics.solar_position` computes the hour angle against the **82.5 °E IST standard
meridian** (`physics.py:38,57`) and would be wrong on UTC input.

**Only 8 calls total** (6 ERA5 zones + Pune + Nagpur), because 180 users share 39 coordinates
which collapse onto 8 weather series. Free tier is ample by orders of magnitude.

### 3.2 Open-Meteo forecast — live serving (the default)

`OpenMeteoProvider.hourly` (`weather.py:129`) computes `past_days` and `forecast_days` from the
requested span, clipped to the API's limits of **92 past days and 16 forecast days**
(lines 131–132). Same 14 `HOURLY_VARS`, same `timezone=Asia/Kolkata`. Non-timestamp columns are
coerced numeric and `.interpolate(limit_direction="both")` (line 145).

Response → feature mapping (`derive_api_columns`, line 82):

| Open-Meteo field | Feature column | Transform |
|---|---|---|
| `shortwave_radiation` | `solar_irradiance_w_m2` | direct |
| `direct_normal_irradiance` | `dni_w_m2` | direct |
| `diffuse_radiation` | `dhi_w_m2` | direct |
| `temperature_2m` | `temperature_c` | direct |
| `apparent_temperature` | `feels_like_c` | direct |
| `relative_humidity_2m` | `humidity_pct` | direct |
| `dew_point_2m` | `dew_point_c` | direct |
| `cloud_cover` | `cloud_cover_pct` | direct |
| `surface_pressure` | `air_pressure_hpa` | direct |
| `precipitation` | `precip_qpf_mm` | direct |
| `wind_speed_10m` | `wind_speed_kmh` | direct |
| `wind_gusts_10m` | `wind_gust_kmh` | direct |
| `wind_direction_10m` | `wind_direction_deg` | direct |
| `weather_code` | `weather_condition` | `physics.WMO_CONDITION` lookup — **then dropped**, it is in `EXCLUDED_COLUMNS` |
| *derived* | `precip_probability_pct` | `100 · (1 − e^(−2.5·rain))` |
| *derived* | `thunderstorm_probability_pct` | 90 if code ∈ {95,96,99}, else `100·(1−e^(−0.8·rain))` clipped to 60 |
| *derived* | `uv_index` | `clip(ghi / 92, 0, 13)` |
| *derived* | `visibility_km` | `clip(10 − 0.09·max(RH−55,0) − 1.8·min(rain,3), 0.4, 10)` |

The last four are the mismatch discussed in [§3.5](#35-measured-trainserve-mismatches).

**Auth:** none. **Retries:** 3 attempts, 60 s timeout, 5 s/10 s backoff (`_fetch_json`, line 69);
then `WeatherUnavailable`, which `serve.py` maps to **HTTP 503**. **Gaps:** `_clip_to_span`
reindexes to a complete hourly range, interpolates with a warning, and raises if
`temperature_c` is still NaN. **Caching: none** — every request refetches. Localities repeat
heavily (up to 32 users per coordinate), so a short-TTL cache on rounded lat/lon would eliminate
most calls. Not implemented.

**Free-tier math:** Open-Meteo's non-commercial limit is ~10,000 calls/day. 180 users × 3
horizons = 540 calls per full refresh; even hourly refreshes of all users (12,960/day) would
exceed it, but with a per-coordinate cache that falls to 8 × 24 = **192 calls/day**. Sufficient.
**Commercial use requires their paid plan — not addressed in the code.**

### 3.3 Google Weather API — live serving (optional)

`GoogleWeatherProvider` (`weather.py:170`). Request:

```
GET https://weather.googleapis.com/v1/forecast/hours:lookup
    ?key=<KEY>&location.latitude=19.076&location.longitude=72.8777
    &hours=168&pageSize=24[&pageToken=...]
```

Trimmed real response (verified 2026-08-08 against a live key):

```json
{ "forecastHours": [ {
    "interval": { "startTime": "2026-08-08T12:30:00Z" },
    "weatherCondition": { "type": "MOSTLY_CLEAR" },
    "temperature": { "unit": "CELSIUS", "degrees": 28.9 },
    "feelsLikeTemperature": { "degrees": 34.5 },
    "dewPoint": { "degrees": 25.2 },
    "relativeHumidity": 80, "cloudCover": 24, "uvIndex": 0,
    "thunderstormProbability": 40,
    "precipitation": { "probability": { "percent": 15 }, "qpf": { "quantity": 0.09 } },
    "airPressure": { "meanSeaLevelMillibars": 1005.19 },
    "wind": { "speed": { "unit": "KILOMETERS_PER_HOUR", "value": 18 },
              "gust": { "value": 35 }, "direction": { "degrees": 262 } },
    "visibility": { "unit": "KILOMETERS", "distance": 16 }
  } ],
  "nextPageToken": "...", "timeZone": { ... } }
```

Flattened by `_flatten_google_hour` (line 270) onto the same column names.
**Wind is confirmed `KILOMETERS_PER_HOUR`**, matching training units.

**Two hard limits:**

1. **No irradiance at all.** Google returns cloud cover and nothing optical, but three features
   need GHI/DNI/DHI. `_add_irradiance` reconstructs them from `physics.ghi_from_cloud_cover`
   (Kasten-Czeplak) + `physics.erbs_decomposition`. This is the project's weakest link and its
   cost is measured in [§3.6](#36-what-switching-to-google-actually-costs).
2. **24 hours of history** (`GOOGLE_MAX_HISTORY_HOURS`). The window needs up to **336 h**, so
   this provider **cannot serve a window alone** and raises rather than padding.

**Auth:** `read_api_key()` (`weather.py:80`) reads `GOOGLE_WEATHER_API_KEY`, else the first
non-comment line of `.secrets/google_weather_api_key[.txt]`. **Not hardcoded.** `.secrets/`
carries a `.gitignore` of `*`. Logging uses `mask_key()`, never the raw value.

**Pagination:** `hours:lookup` caps a page at 24 entries **and silently ignores a larger
`pageSize`**, so `_fetch_all_hours` chains `nextPageToken` for up to 12 pages and warns on a
short horizon.

**Cost:** Google Weather API is billed per call on Google Maps Platform with a monthly free
allowance. 7 pages × 3 horizons × 180 users = 3,780 calls per full refresh. **The exact price
tier is not referenced in the code — see [§15](#15-️-needs-confirmation).**

**Measured latency: 170 s per page** — constant to a tenth of a second across repeated calls,
with DNS/TCP/TLS all completing in 0.1 s once warm, and unchanged outside the sandbox. A 168-hour
forecast took **23 minutes** (8 pages). This looks like a network-path pathology (MTU black hole
or packet loss on the route) rather than an API property, and **must be re-measured on the
deployment host.**

### 3.4 `google-hybrid` — the only workable Google arrangement

`HybridProvider` (`weather.py:224`) splits the span at the current hour: **past hours from
Open-Meteo** (or a caller-supplied `history_frame` of stored observations), **forward hours from
Google**. It asserts both column sets match before concatenating rather than reindexing to a
union, so a provider that dropped a field fails loudly.

### 3.5 Measured train/serve mismatches

Both were found by `weather.clamp_to_training_range`, which holds live values inside
`config.WEATHER_TRAINING_RANGE` (the observed min/max over all 3,157,920 training rows) and warns
on every clamp. Wired into `_clip_to_span`, the single choke point all providers pass through.

| Field | Training range | Live value | Rows clamped | Cause |
|---|---|---|---|---|
| `visibility_km` | [0.6, 10.0] | **flat 16.0** (Google) | **168/168** | Training data was itself clipped at 10 by `derive_api_columns`; Google reports 16 |
| `thunderstorm_probability_pct` | [0.0, 60.0] | up to **90** (Open-Meteo) | 27/504 | The `90.0` branch for WMO codes 95/96/99 never fired in the ERA5 archive, so training never saw it; live forecasts do return those codes |

The second affects the **default** provider, not just Google. Both would otherwise have been fed
to a scaler fitted on a narrower range, producing out-of-distribution z-scores silently.

### 3.6 What switching to Google actually costs

`src/provider_parity.py` rebuilds every irradiance-derived feature exactly as the Google path
would, **leaves the targets untouched**, and re-scores the test split:

```bash
python -m src.evaluate --splits test                          # archive weather
python -m src.evaluate --splits test --weather-source google   # Google-shaped weather
```

| Head | Archive (Open-Meteo) | Google-derived | Verdict |
|---|---|---|---|
| `cons_day` | 96.87% / skill +0.340 | 96.68% / +0.300 | fine |
| `prod_day` | 97.28% / skill +0.603 | **87.00% / −0.899** | **loses to a one-line baseline** |
| `cons_week` | 97.30% / skill +0.072 | 97.02% / −0.023 | marginal either way |
| `prod_week` | 96.62% / skill +0.526 | 92.72% / −0.019 | **skill eliminated** |
| `cons_month` | 98.15% / skill +0.649 | 98.15% / +0.649 | unaffected |
| `prod_month` | 95.94% / skill +0.437 | 96.14% / +0.465 | unaffected |

Input-error table from the same run: reconstructed GHI is **27.7% WAPE** off the archive, DNI
**41.4%**. Consumption barely cares (weather is a weak driver of household load); month
production barely cares (past ~10 days it already rests on clear-sky climatology); **day and week
production — the actual solar-forecasting job — is exactly what breaks.**

**Confirmed live**, same site and same feed through both providers
(`tools/check_google_weather.py`, 2026-08-08, real Google key):

| Horizon | Open-Meteo cons | Google cons | Open-Meteo prod | Google prod | Production diff |
|---|---|---|---|---|---|
| day | 8.744 | 9.170 | 24.193 | 18.576 | **−23.2%** |
| week | 56.719 | 54.214 | 146.553 | 107.243 | **−26.8%** |
| month | 248.616 | 249.130 | 375.175 | 350.655 | −6.5% |

Consumption moves ≤4%; day and week production drop by a quarter; month barely moves. The same
pattern as the 42,000-window test-split measurement above, on one live site — the cloud-cover
reconstruction systematically under-reads irradiance and the short-horizon production heads carry
it straight through.

`ghi_from_cloud_cover` was refitted on the train split
(`tools/fit_cloud_attenuation.py`): a=0.59, b=0.70 versus the literature 0.75/3.4. GHI MAE
120.3→107.3 (train) and 125.0→108.3 (test), but **106.2→108.3 on validation, i.e. worse**, and
the residual bias flips sign across splits (+1.5 / +83 / −21 W/m²). The true curve is seasonal;
a single global pair is a compromise.

### 3.7 Commercial use and licensing — ACTION REQUIRED

The end use is commercial and the training CSV contains **53,684,640 ERA5-derived values** (17
weather columns × 3,157,920 rows). Two *separate* licences apply and conflating them is the easy
mistake:

| Layer | What it governs | Commercial use | Obligation |
|---|---|---|---|
| **ERA5 / Copernicus C3S** — the underlying data | The physical weather values | **Permitted** under the Copernicus licence | **Attribution to Copernicus/C3S required** |
| **Open-Meteo** — the API service that delivered them | Your right to *call* the endpoints | **Free tier is non-commercial.** Commercial use requires their paid subscription | Their data is published **CC-BY-4.0 → attribution required** |

So the *data* is commercially usable; **the free API access is not.** Both calls in this project
hit the free endpoints with no key and no subscription:
`archive-api.open-meteo.com/v1/archive` (dataset build) and `api.open-meteo.com/v1/forecast`
(every live prediction). The second is the one that matters at scale — it runs on every request in
production, indefinitely.

**Three things to do before commercial launch:**

1. **Buy the Open-Meteo commercial plan**, or move to a provider whose terms you already hold.
   The archive call is 8 requests total and arguably de minimis; the *serving* call is not.
2. **Add attribution.** Create `NOTICE` / `ATTRIBUTION.md` crediting Copernicus C3S (ERA5) and
   Open-Meteo (CC-BY-4.0), and surface it wherever forecasts are shown to customers. This costs
   nothing and is currently missing entirely.
3. **Add a `LICENSE`** for your own code, and settle the `data/raw/` provenance
   ([§15](#15-️-needs-confirmation) item 2) — real customer meter data carries privacy obligations
   (India's DPDP Act) that a synthetic demo does not.

**If you ever switch to Google:** Maps Platform terms are considerably stricter than Open-Meteo's
on **storing and redistributing** responses — limited caching only, no redistribution. Committing
Google responses into a training CSV, as this project does with ERA5, would likely breach them.
Google is a *serving* provider under those terms, not a training-corpus source.

> These are engineering observations from reading the code and the providers' published terms as I
> understand them, current to my knowledge cutoff. **Verify both licences at source and have
> counsel confirm before commercial launch** — do not treat this table as legal advice.

### 3.8 Comparison table

| Dimension | Open-Meteo | Google Weather API |
|---|---|---|
| **Used by this project?** | **Yes — the default and the recommended path** | Implemented and live-tested; **not the default** |
| Cost | Free non-commercial; paid tier for commercial | Billed per call on Google Maps Platform (tier not in code) |
| API key | **Not required** | **Required** |
| Rate limit | ~10k calls/day non-commercial | Per Maps Platform quota |
| Historical archive | **ERA5 from 1940** (archive API); 92 days on the forecast API | **24 hours** |
| Forecast horizon | 16 days | 240 hours (10 days) |
| Page size | Whole span in one call | **24 hours/page**, token-paginated |
| **Irradiance (GHI/DNI/DHI)** | **Yes, native** | **No — must be reconstructed from cloud cover** |
| Spatial resolution | ERA5 ~0.25° archive; ~1–11 km forecast models | Not stated in code |
| Coverage | Global | Global, some fields regionally absent |
| Measured latency (this host) | **~0.3 s** | **170 s/page → 23 min for 168 h** |
| Underlying models | ERA5 reanalysis (archive); ICON/GFS/IFS ensemble (forecast) | Google proprietary |
| ToS on storing/redistributing | Permissive enough that responses are committed in the training CSV — **not verified in code** | Maps Platform terms restrict caching/redistribution — **not verified in code** |
| Integration effort | One call, one dataframe | Pagination + irradiance reconstruction + hybrid span-splitting |
| Train/serve parity | **Same source as the training data** | Different source, different distributions |

### 3.9 Why Open-Meteo is preferred here — grounded in this project

1. **Historical archive depth is a hard requirement.** The training CSV needs 2 years × 8 zones
   of hourly weather. Google offers 24 hours. Google could not have built this dataset.
2. **Irradiance is the causal driver of the production target.** `solar_generation_kwh` is
   literally computed from POA, which comes from DNI/DHI/GHI. Open-Meteo supplies them; Google
   does not, and the reconstruction costs `prod_day` 10 accuracy points and all of its skill
   ([§3.6](#36-what-switching-to-google-actually-costs)).
3. **Train/serve parity is free.** Serving through Open-Meteo means inference weather comes from
   the same provider and the same variable names as training. Google introduces a distribution
   shift on top of the four already-derived fields.
4. **Call volume fits the free tier** with a per-coordinate cache (192 calls/day) — and only 8
   calls were needed for the whole dataset.
5. **No key means no deployment burden**: no secret store, no billing account, no key rotation,
   no `.secrets/` directory to get wrong.
6. **Latency**: 0.3 s vs 23 minutes measured. Google as measured here cannot sit behind a
   synchronous HTTP endpoint at all.

### 3.10 The honest trade-off

What Open-Meteo gives up: **no commercial SLA on the free tier**, no support contract, and
commercial use requires their paid plan. ERA5 is reanalysis, so the "observed" weather the
targets were generated from is itself a model output, not station data. And a single free provider
is a single point of failure with no contractual remedy.

**Switch to Google if:** you need a contractual SLA and support; you are already on Maps Platform;
or Open-Meteo's commercial terms become a blocker. **If you do switch, retrain on Google-shaped
features** (`provider_parity.apply_google_weather` applied at build time) so the model learns the
reconstruction's biases rather than being surprised by them — a consistent transform is
absorbable, which is exactly why month production is already unaffected. Do **not** serve
Google-shaped inputs to the archive-trained checkpoints for day or week production.

**Both are used, for different things, only in the hybrid:** Open-Meteo for the window's past
hours (Google cannot reach them) and Google for the forward hours. That split exists purely
because neither provider spans the request.

---

## 4. Features

**84 processed features** = 63 numerical (scaled) + 9 unscaled flags + 12 one-hot columns.
Order is `NUMERICAL_COLUMNS + NON_SCALED_COLUMNS + one-hot` — a **hard contract** stored in each
checkpoint as `feature_names` and verified by `predict.verify_feature_contract`.

### 4.1 Used features

`O` = from the weather API, `P` = physics-derived, `H` = from the meter history, `S` = static site
attribute, `C` = calendar.

| # | Feature | dtype | Description | Example | Src |
|---|---|---|---|---|---|
| 1 | `energy_consumed_kwh` | float32 | This hour's consumption | 0.41 | H |
| 2–4 | `lag_1h`, `lag_24h`, `lag_168h` | float32 | Consumption 1 h / 1 d / 1 w ago | 0.39 | H |
| 5–7 | `rolling_mean_24h`, `rolling_std_24h`, `rolling_mean_168h` | float32 | Trailing consumption stats (shifted 1 h) | 0.29 | H |
| 8 | `cons_samehour_avg_7d` | float32 | Mean of this hour on the last 7 days | 0.31 | H |
| 9 | `solar_generation_kwh` | float32 | This hour's generation | 2.86 | H |
| 10–12 | `solar_lag_1h/24h/168h` | float32 | Generation 1 h / 1 d / 1 w ago | 2.71 | H |
| 13–15 | `solar_rolling_mean_24h`, `solar_rolling_std_24h`, `solar_rolling_mean_168h` | float32 | Trailing generation stats | 0.89 | H |
| 16 | `solar_samehour_avg_7d` | float32 | Mean of this hour on the last 7 days | 2.9 | H |
| 17 | `self_consumed_kwh` | float32 | `min(generation, consumption)` | 0.41 | H |
| 18 | `surplus_kwh` | float32 | `generation − consumption` (signed) | 2.45 | H |
| 19 | `fed_to_grid_kwh` | float32 | `max(generation − consumption, 0)` | 2.45 | H |
| 20 | `grid_import_kwh` | float32 | `max(consumption − generation, 0)` | 0.0 | H |
| 21 | `battery_level_kwh` | float32 | 24-h rolling sum of exports, clipped at capacity | 5.0 | H |
| 22–35 | `temperature_c`, `feels_like_c`, `humidity_pct`, `cloud_cover_pct`, `precip_probability_pct`, `precip_qpf_mm`, `air_pressure_hpa`, `wind_speed_kmh`, `wind_gust_kmh`, `wind_direction_deg`, `visibility_km`, `thunderstorm_probability_pct`, `uv_index`, `dew_point_c` | float32 | The Google-API field set, same names | 28.9 | **O** |
| 36–38 | `solar_irradiance_w_m2`, `dni_w_m2`, `dhi_w_m2` | float32 | GHI / direct-normal / diffuse | 413.6 | **O** |
| 39 | `clear_sky_ghi_w_m2` | float32 | Haurwitz clear-sky ceiling | 802.1 | P |
| 40 | `clearness_index` | float32 | `GHI / clear-sky`, 0 when sun is down | 0.52 | P |
| 41 | `poa_irradiance_w_m2` | float32 | Plane-of-array on the tilted panel | 170.3 | P |
| 42–43 | `solar_elevation_deg`, `solar_azimuth_deg` | float32 | NOAA solar position | 43.2 / 250.1 | P |
| 44 | `day_length_h` | float32 | Daylight hours that date | 13.0 | P |
| 45 | `panel_temp_c` | float32 | NOCT cell temp; **ambient for consumers, not 0** | 40.6 | P |
| 46–47 | `latitude`, `longitude` | float32 | Site coordinates | 19.038 | S |
| 48–55 | `fcst_{ghi,clearness,cloud,temp}_mean_{24,168}h` | float32 | **Forward** means over the next 24 h / 168 h | 198.0 | O |
| 56–63 | `household_size`, `sanctioned_load_kw`, `base_consumption_kwh`, `tariff_rate_inr`, `panel_capacity_kw`, `panel_tilt_deg`, `inverter_capacity_kw`, `battery_storage_kwh` | float32 | Static site attributes | 5.0 | S |
| 64–69 | `hour_sin/cos`, `day_sin/cos`, `month_sin/cos` | float32 | Cyclic encodings (**unscaled**, already in [−1,1]) | 0.71 | C |
| 70–72 | `is_weekend`, `is_holiday`, `is_peak_hours` | float32 | Binary flags (**unscaled**) | 1.0 | C |
| 73–74 | `user_type_*` | float32 | One-hot: CONSUMER, PROSUMER | 1.0 | S |
| 75–76 | `connection_type_*` | float32 | One-hot: Commercial, Residential | 1.0 | S |
| 77–80 | `tariff_category_*` | float32 | One-hot: LT-1A, LT-1B, LT-2, LT-2A | 1.0 | S |
| 81–84 | `discom_*` | float32 | One-hot: Adani Electricity, BEST, MSEDCL, Tata Power | 1.0 | S |

### 4.2 Engineered features and why

- **Lags / rolling / same-hour** (`feature_math.add_history_features`): household load is strongly
  persistent and strongly diurnal. All are `.shift(1)`-based so the current row never sees itself,
  and all are computed **within `groupby("user_id")`** so no feature crosses a user boundary.
- **Forward weather aggregates** (`add_forecast_features`): the model must know what the weather
  will *be*, not only what it was. At training these are **perfect-prog** — built by shifting
  *observed* weather backwards — so they are more accurate than any real forecast.
  `config.FORECAST_NOISE = {24: 0.12, 168: 0.35}` multiplicative noise is injected at training
  time only (`WindowDataset.__getitem__`) to stop the model trusting a forecast more than one
  deserves. **The 0.12/0.35 values have no derivation in the code** — see [§15](#15-️-needs-confirmation).
- **Cyclic encodings**: sin/cos of hour, weekday, month avoids the 23→0 discontinuity that a raw
  integer hour imposes.
- **Energy flows**: `self_consumed`, `surplus`, `fed_to_grid`, `grid_import` are algebraic
  functions of the two meter columns — redundant in principle, but they hand the network the
  net-metering decomposition directly.
- **Solar geometry**: exactly computable for *any* future timestamp from lat/lon/date alone. This
  is what lets the 720-hour horizon degrade to climatology instead of becoming impossible when the
  weather forecast runs out at ~day 10.

### 4.3 Dropped features and why

From `config.EXCLUDED_COLUMNS`:

| Dropped | Reason (stated in `config.py:47`) |
|---|---|
| `city`, `area`, `pincode` | Redundant with lat/lon, which is continuous. A locality category **can never generalise to a pincode the model has not seen** — the stronger argument. |
| `season`, `hour`, `day_of_week`, `month` | Replaced by cyclic encodings; a raw integer month implies 12 is far from 1. |
| `weather_condition` | A text label fully implied by cloud cover and precipitation. |
| `panel_efficiency_pct`, `installation_year`, `panel_orientation`, `era5_zone` | Generated by the builder but **never written to the CSV**. `panel_orientation` is used to compute POA and then discarded — see [§15](#15-️-needs-confirmation). |

**No leakage found in the feature set.** Every history feature is `.shift(1)`-based; every
forecast feature is strictly forward-looking; both are grouped by user. The targets are forward
sums that never appear as inputs.

### 4.4 Feature importance

**None. The code computes no feature importance, no permutation importance, no ablation.** With
84 features on synthetic targets this is a real gap — `battery_level_kwh`, the four derived
weather fields, and `household_size`/`panel_tilt_deg` are all plausible dead weight, and nothing
in the repo tests that. All 84 are retained without evidence.

---

## 5. Target columns

Nine target columns exist; **six are used as labels** (two per model) and all nine gate row
validity.

| Column | Unit | Model | Meaning |
|---|---|---|---|
| `target_day24` | **kWh** | day, head 0 | Consumption summed over t+1 … t+24 |
| `target_prod_day24_per_kwp` | **kWh/kWp** | day, head 1 | Generation over t+1 … t+24, ÷ panel kW |
| `target_week` | **kWh** | week, head 0 | Consumption over t+1 … t+168 |
| `target_prod_week_per_kwp` | **kWh/kWp** | week, head 1 | Generation over t+1 … t+168, ÷ panel kW |
| `target_month` | **kWh** | month, head 0 | Consumption over t+1 … t+720 |
| `target_prod_month_per_kwp` | **kWh/kWp** | month, head 1 | Generation over t+1 … t+720, ÷ panel kW |
| `target_prod_{day24,week,month}` | **kWh** | — | Raw kWh generation totals; **used for evaluation**, not as labels |

### 5.1 Derivation

```python
# feature_math.forward_sum
series.shift(-1).rolling(hours, min_periods=hours).sum().shift(-(hours - 1))   # sum of t+1 … t+h

# feature_math.add_targets
df[f"target_{horizon}"]              = groupby("user_id")["energy_consumed_kwh"].transform(forward_sum)
df[f"target_prod_{horizon}"]         = groupby("user_id")["solar_generation_kwh"].transform(forward_sum)
df[f"target_prod_{horizon}_per_kwp"] = df[f"target_prod_{horizon}"] / df["panel_capacity_kw"].replace(0, nan)
```

### 5.2 Why production is per-kWp

Dividing by installed capacity makes the model **portable across roof sizes**: a 7 kW install in
a locality the model never saw needs no retraining, just a multiplication at serving time. This is
the single most consequential design decision in the project, and it is why `src/units.py` exists
— every output boundary must convert back.

`min_periods=hours` means the **last 24 / 168 / 720 rows per user are NaN by construction**. This
is correct: a zero target would be a false label. `dataset.window_index` drops those windows via
the `valid` mask, and because the check spans **all nine** target columns, the 720-hour month tail
governs all three models.

### 5.3 Distribution

Measured for `USR_P_M014` (Dharavi, 5 kW), monthly averages:

| | Generation kWh/day | Consumption kWh/day |
|---|---|---|
| Apr 2023 (peak) | 28.73 | 7.87 |
| **Jul 2024 (monsoon trough)** | **8.03** | 6.81 |
| Dec 2024 | 21.84 | 6.97 |

**Strong seasonality on production — a 3.6× swing** between April and July. Consumption is nearly
flat (6.5–8.2), because the only weather term in its generator is a mild cooling factor above
28 °C.

**Production is exactly 0 for every night hour and for all 105 consumers.** Two consequences:

- **MAPE is unusable** — it divides by zero. WAPE is used instead
  (`evaluate.metrics`: `Σ|error| / Σ|actual|`).
- The production head is **masked to prosumer rows** in the loss, and its scaler is fit on
  prosumer rows only, or the ~58% all-zero consumer rows would collapse the scale.

`solar_generation_kwh` is clipped at `inverter_capacity_kw`, so the upper tail is truncated by
design. Random 4–48 h outages inject zero-generation stretches during daylight — genuine outliers,
deliberately.

---

## 6. How prediction works

### 6.1 Model

**One architecture, three independently trained instances.** No weight sharing.

```
Input (window, 84)
  → LSTM(128, batch_first)          109,568 params
  → Dropout(0.2)
  → LSTM(64,  batch_first)           49,664 params
  → take last timestep out[:, -1, :]
  → Linear(64 → 64) + ReLU            4,160 params
  → Linear(64 → 2)                      130 params
Output (batch, 2) = [consumption_scaled, production_per_kwp_scaled]
                                   ─────────────
                                   163,522 total
```

| Model | Window | Horizon | Targets |
|---|---|---|---|
| `day` | 72 h | 24 h | `target_day24`, `target_prod_day24_per_kwp` |
| `week` | 168 h | 168 h | `target_week`, `target_prod_week_per_kwp` |
| `month` | 168 h | 720 h | `target_month`, `target_prod_month_per_kwp` |

### 6.2 Why an LSTM, and why this one

**No alternative model is implemented or compared anywhere in the repository.** There is no
gradient-boosting baseline, no linear model, no comparison table. The only competitor is the
naive baseline in `evaluate.window_baselines`.

The stated rationale (`config.py:3`) is not about model selection at all — it is that the
architecture is **held identical to v1** so any change in results is attributable to the data and
features rather than the model. That is a sound experimental control and a poor model-selection
argument. For cumulative-total regression on tabular-plus-lag features, **gradient boosting would
be the standard strong baseline and is conspicuously absent.** See
[§14](#14-limitations-and-next-steps).

`ReLU` on the hidden dense layer, **no activation on the output** — correct for unbounded
regression. Dropout 0.2 between the LSTM stacks only.

### 6.3 Input → output contract

| Stage | Shape | Units |
|---|---|---|
| Meter feed | `(window + 168, 3)` | kWh/h |
| After feature build | `(window, 84)` | mixed, raw |
| After `build_matrix` | `(window, 84)` float32 | scaled |
| Model input | `(1, window, 84)` | scaled |
| Model output | `(1, 2)` | **scaled** |
| After `inverse_scale` | `(2,)` | kWh and **kWh/kWp** |
| After `production_to_kwh` | `(2,)` | **kWh, kWh** |
| After consumer guard + clip | `Forecast` dataclass | **kWh** |

### 6.4 Loss

`model.masked_multihead_mse` — per-head MSE in **scaled space**, averaged across heads:

```python
losses[0] = squared_error[:, 0].mean()                                        # consumption, all rows
losses[1] = (squared_error[:, 1] * prosumer_mask).sum() / mask.sum().clamp(1) # production, prosumers only
total     = torch.stack(losses).mean()
```

Masking production to prosumers is essential: 105 of 180 users have a constant-zero production
target that would otherwise dominate the head and teach it nothing. **The mask is in the loss, not
in the weights** — the network still emits an arbitrary number for a consumer, which is why
`units.apply_consumer_guard` must be re-applied at every output boundary. v1 once reported a
consumer generating 94.959 kWh.

### 6.5 Evaluation metrics

| Metric | Formula | Unit | Why |
|---|---|---|---|
| MAE | `mean(|pred − actual|)` | **kWh** | Directly interpretable; robust to the outage outliers |
| RMSE | `sqrt(mean(error²))` | **kWh** | Penalises the large monsoon misses |
| R² | `1 − SSE/SST` | unitless | Scale-invariant; comparable across horizons |
| WAPE | `Σ|error| / Σ|actual|` | % | **Replaces MAPE**, which is undefined at night |
| `accuracy_pct` | `100 · (1 − WAPE)` | % | Stakeholder-facing restatement of WAPE |
| **`skill`** | `1 − MAE_model / MAE_baseline` | unitless | **The metric that decides** |

`skill` is decisive because household energy is strongly persistent, so "yesterday's total" is a
serious competitor. In v1 a head scored **97.58% accuracy and still lost to a one-liner**.
Accuracy quoted without skill overstates the model.

---

## 7. Preprocessing pipeline

In execution order.

| # | Step | Where | Fit on | Leakage risk |
|---|---|---|---|---|
| 1 | Read CSV, cast numerics to float32 | `dataset.load_frame` | — | none |
| 2 | Sort by `(user_id, timestamp)` | `load_frame:43` | — | none — required for correct windows |
| 3 | Fit `OneHotEncoder(handle_unknown="ignore")` on 4 categoricals | `fit_preprocessors:54` | **train only** | none |
| 4 | Fit `StandardScaler` on 63 numerical columns | `fit_preprocessors:58` | **train only** | none |
| 5 | Fit **6 separate** target `StandardScaler`s | `fit_preprocessors:66–75` | **train only** | none |
| 6 | `fillna(0)` then `scaler.transform`, block-wise | `build_matrix:113` | — | **see below** |
| 7 | Flags passed through unscaled | `build_matrix:115` | — | none |
| 8 | Build valid-window index; drop windows whose target row has any NaN | `window_index` | — | none |
| 9 | Subsample surviving windows with `STRIDE = 6` | `window_index:148` | — | none |
| 10 | Inject `FORECAST_NOISE` into forecast columns | `WindowDataset.__getitem__` | **train split only** | none |

`train.py:223` is the line that matters:

```python
artifacts = v2ds.fit_preprocessors(frame[frame.split == "train"])
```

**Every scaler and the encoder are fit on the training split alone.** No leakage from validation
or test into any transform. Combined with the chronological split, the temporal hygiene here is
correct.

### 7.1 Missing-value handling — and the one real hazard

`build_matrix` does `.fillna(0)` **before** scaling. For a feature whose training mean is not
zero, a NaN therefore becomes a confident wrong value rather than "unknown". This bit hard once:
`--from-dataset` anchored on the final row of the CSV where `fcst_*_168h` is NaN by construction,
so the model was told the next week would have zero irradiance and 0 °C, and day production came
back **4.577 kWh against a baseline of 21.162**.

Two guards now exist and **must not be removed**:

- `predict.verify_forecast_columns` — raises if any `fcst_*` column is NaN, placed inside
  `predict_from_window` so **no path can skip it**, including the dataset smoke test.
- `live_features.validate_readings` — rejects short or holed feeds outright rather than repairing
  them. Too little history producing zero-filled lags and a confident answer was v1's failure mode.

### 7.2 Inference-time application

Identical objects, loaded from disk: `predict.load_preprocessors()` reads the four `.pkl` files
and `build_matrix` is **the same function** used in training. `physics.py` and `feature_math.py`
are imported by **both** `tools/build_training_dataset.py` and `src/live_features.py`, so a lag or
a transposition cannot be computed differently at serving than at training.

`predict.verify_feature_contract` compares the checkpoint's stored `feature_names` against the
live order and refuses to serve on mismatch — reordering a feature-creation line would otherwise
misalign every input with no crash.

---

## 8. Target scaling and inverse transform audit (kWh)

Answered one by one.

### 8.1 Is the kWh target scaled at all?

**Yes.** `sklearn.preprocessing.StandardScaler`, instantiated in
`src/dataset.py:70–74` inside `fit_preprocessors`:

```python
target_scaler[kind] = {
    "consumption": StandardScaler().fit(cons[np.isfinite(cons)].reshape(-1, 1)),
    "production":  StandardScaler().fit(prod[prosumer & np.isfinite(prod)].reshape(-1, 1)),
    "targets":     spec["targets"],
}
```

**Six separate scaler objects** — one per (horizon × head) — held in a dict keyed by
`day`/`week`/`month`.

**Is it the same scaler used on the input features? No.** The feature scaler is a distinct
`StandardScaler` fit on `cfg.NUMERICAL_COLUMNS` at line 58 and persisted separately as
`scaler_v2.pkl`; targets go to `target_scaler_v2.pkl`. **No bug here** — features and targets are
never fit by one object.

Two details worth noting, both correct:

- The **production** scaler is fit on `prosumer & isfinite` rows only. Including the ~58% of
  all-zero consumer rows would drag the mean toward zero and shrink the scale, distorting every
  prosumer prediction.
- Both use `np.isfinite` masks, so the NaN horizon tails do not participate in the fit.

### 8.2 What is fed to the model?

**Scaled values.** There is no `model.fit()` — this is PyTorch. Targets are scaled in
`dataset.prepare:222–227`:

```python
cons = part[cons_col].to_numpy(dtype=np.float64)      # raw kWh
prod = part[prod_col].to_numpy(dtype=np.float64)      # raw kWh/kWp
targets = np.stack([
    (cons - scalers["consumption"].mean_[0]) / scalers["consumption"].scale_[0],
    (prod - scalers["production"].mean_[0])  / scalers["production"].scale_[0],
], axis=1).astype(np.float32)                          # → (n_rows, 2) float32, scaled
```

The tensor reaching the loss is `(batch, 2) float32` scaled
(`WindowDataset.__getitem__` → `train.run_epoch:80`):

```python
loss, head_losses = masked_multihead_mse(model(x), y, mask, n_consumption=1)
```

**Note the `reshape`/`ravel` round-trip is avoided entirely.** `prepare` applies the affine
transform manually with `mean_[0]` / `scale_[0]` rather than calling
`scaler.transform(...).ravel()`. Arithmetically identical, and it sidesteps the 1-D/2-D shape
juggling that is a common source of silent bugs. `inverse_scale` mirrors it exactly.

### 8.3 Where was the scaler fit?

**On the training split only.** `train.py:223`:

```python
artifacts = v2ds.fit_preprocessors(frame[frame.split == "train"])
```

`train_df` inside `fit_preprocessors` is therefore the chronological train slice
(2023-01-01 → 2024-06-30). **No target leakage.** The split is by timestamp, so no future
information — not even the target's mean and variance — reaches the scaler.

`evaluate.py` and `predict.py` both call `load_preprocessors()`, which reads the persisted
train-fitted objects. They never refit.

### 8.4 Is the output inverse-transformed?

**Yes, in both paths, before any metric or any returned value.**

**Evaluation** — `evaluate.score_split:126–137`:

```python
cons_pred   = units.inverse_scale(raw[:, 0], scalers["consumption"])
cons_actual = part[f"target_{suffix}"].to_numpy()[rows]                    # raw kWh from the CSV
prod_pred   = units.production_kwh_from_prediction(
                  units.inverse_scale(raw[:, 1], scalers["production"]), capacity, is_prosumer)
prod_actual = part[f"target_prod_{suffix}"].to_numpy()[rows]               # raw kWh from the CSV
```

Note that the actuals are read from the **raw, unscaled** CSV columns — and for production from
`target_prod_*` (kWh) rather than `target_prod_*_per_kwp`. So predictions are inverse-scaled *and*
capacity-multiplied before being compared against genuine kWh. **Every metric in
[§10](#10-results) is in kWh.**

**Serving** — `predict.predict_from_window:174–178`, the same two steps.

`units.inverse_scale` is a hand-rolled affine rather than `scaler.inverse_transform`:

```python
return np.asarray(values, dtype=np.float64) * scaler.scale_[0] + scaler.mean_[0]
```

Equivalent for `StandardScaler`, and it avoids the reshape. It would break silently if the scaler
were ever swapped for `MinMaxScaler` — a latent coupling, not a current bug.

### 8.5 Which units are the reported numbers in?

Every metric in `evaluate.metrics` carries an explicit unit, and the report JSON records
`"unit": "kWh"` plus `"production_head_trained_in": "kWh per kWp, converted to kWh for every
metric here"`.

| Metric | Unit |
|---|---|
| `mae_kwh` | **kWh** |
| `rmse_kwh` | **kWh** |
| `baseline_mae_kwh` | **kWh** |
| `r2` | unitless |
| `wape_pct` | % |
| `accuracy_pct` | % |
| `skill` | unitless |

**No metric is reported in scaled units.** No kWh-equivalent arithmetic is needed.

For reference, the training-loss numbers in [§9](#9-training-setup-and-hyperparameter-tuning)
(`best_val_loss` ≈ 0.0090 / 0.0387 / 0.0214) **are** in scaled² units — they are MSE on
standardised targets and are **not** kWh². They are usable only for early stopping and
cross-epoch comparison, never as a reported error.

### 8.6 Inference path, and is the scaler persisted?

**Persisted: yes.** `dataset.save_preprocessors` writes four `joblib` artifacts alongside the
checkpoints, and training calls it **before the first epoch** (`train.py:224`):

```
artifacts/preprocessing_v2/scaler_v2.pkl          # feature StandardScaler
artifacts/preprocessing_v2/encoder_v2.pkl         # OneHotEncoder
artifacts/preprocessing_v2/target_scaler_v2.pkl   # the 6 target scalers
artifacts/preprocessing_v2/feature_config_v2.pkl  # final_feature_order + column lists
```

`load_preprocessors` raises `FileNotFoundError` naming the missing files if any are absent, rather
than proceeding. **Not a deployment blocker.**

Single-sample path, runnable:

```python
import pandas as pd
from src import live_features as lf, predict, weather

profile = lf.UserProfile.from_mapping({
    "user_id": "USR_P_M014", "user_type": "PROSUMER",
    "latitude": 19.038, "longitude": 72.8538,
    "household_size": 4, "sanctioned_load_kw": 5.0,
    "base_consumption_kwh": 8.4, "tariff_rate_inr": 6.5,
    "connection_type": "Residential", "tariff_category": "LT-1A",
    "discom": "BEST", "panel_capacity_kw": 5.0, "panel_tilt_deg": 20.0,
    "inverter_capacity_kw": 5.0, "battery_storage_kwh": 5.0,
    "panel_orientation": "South",
})

readings = pd.read_csv("users/USR_P_M014/feed.csv", parse_dates=["timestamp"])

forecast = predict.predict_live(
    "day", profile, readings,
    provider=weather.get_provider("open-meteo"),   # or "google-hybrid"
    bundle=predict.load_preprocessors(),           # ← the persisted scalers
)
print(forecast.consumption_kwh, forecast.production_kwh)   # kWh, kWh
```

Internally: `build_window_frame` (validate → weather → physics → lags → forecasts) →
`build_matrix` (**feature** scaler + encoder) → `model(...)` → scaled `(2,)` →
`inverse_scale` per head (**target** scalers) → `production_to_kwh` (× 5.0 kW) →
`apply_consumer_guard` → `round(max(x, 0.0), 3)`.

### 8.7 Sanity check — actual vs predicted, real kWh

From `--from-dataset --compare`, anchor 2024-12-24 23:00, day horizon (24 h totals):

| User | Head | Predicted kWh | Actual kWh | Error | Naive baseline kWh |
|---|---|---|---|---|---|
| `USR_P_M001` | consumption | 9.327 | 9.666 | −3.5% | 8.994 |
| `USR_P_M001` | production | 20.787 | 21.375 | −2.8% | 19.837 |
| `USR_P_M014` | consumption | 6.772 | 6.870 | −1.4% | 6.985 |
| `USR_P_M014` | production | 20.951 | 21.939 | −4.5% | 20.198 |
| `USR_C_M060` | consumption | 7.202 | 7.024 | +2.5% | 7.256 |
| `USR_C_M060` | production | **0.000** | 0.000 | — | 0.000 |

Plausible magnitudes, consistent slight under-prediction, and the consumer guard returning a hard
`0.000` rather than the network's undefined output.

**Negative clipping — an inconsistency worth knowing.** `predict_from_window` clips:

```python
consumption_kwh=round(max(consumption_kwh, 0.0), 3),
production_kwh=round(max(production_kwh, 0.0), 3),
```

**`evaluate.py` does not clip.** So a negative prediction — possible in principle, since the
output layer is unbounded and the targets are standardised — would be scored as negative in the
metrics but served as `0.0`. The reported MAE is therefore very slightly *pessimistic* relative to
what the API returns. Small, but the two paths should agree; the clip belongs in `units.py` where
both would inherit it. Rationale for clipping is not stated in code, but negative consumption or
generation is physically impossible.

---

## 9. Training setup and hyperparameter tuning

### 9.1 Split

Covered in [§2.5](#25-split): chronological, `TRAIN_END = 2024-06-30 23:00`, 74.8 / 12.6 / 12.6.
**No cross-validation** — appropriate for time series where fold independence is not available,
though a rolling-origin scheme would be stronger and is absent.

`STRIDE = 6` subsamples surviving windows to every 6th, reducing ~2.3 M candidate windows to
~391 k for the day model. **No rationale in code** beyond matching v1; the likely reason is that
consecutive hourly windows overlap ~99% and add compute without information. **Please confirm.**

### 9.2 Environment and runtime

| | |
|---|---|
| Interpreter | `G:\LSTM\venv\Scripts\python.exe`, Python 3.13.5 |
| Framework | PyTorch 2.11.0+cu128 |
| GPU | NVIDIA RTX 2060 SUPER, 8 GB (peak measured **1,426 MB**) |
| RAM | 32 GB |
| OS | Windows 10 Pro 19045 |
| Seed | 42 (`random`, `numpy`, `torch`, `torch.cuda`) |

Measured runtime: **day 13.3 min, week 21.9 min, month 23.6 min — 58.8 min total.**

Two Windows-specific accommodations, both from real failures:

- `DATALOADER_WORKERS = 0 if sys.platform == "win32" else 4`. Windows *spawns* workers, so each
  pickles its own ~800 MB copy of the feature matrix. Four workers across two loaders was several
  GB of duplication and produced an **OpenBLAS allocation failure**.
- `build_matrix` writes block-wise (`TRANSFORM_BLOCK_ROWS = 250_000`) into a preallocated float32
  array. The one-shot version builds two full-size float64 intermediates (~3 GB transient for a
  2 M-row split). Output verified bit-identical via `np.array_equal`.

### 9.3 Hyperparameters

| Parameter | Value |
|---|---|
| Optimizer | Adam, lr 1e-3 |
| Batch size | 512 |
| Max / min epochs | 50 / **25** |
| Early-stopping patience | 8 (only active at/after epoch 25) |
| LR schedule | `ReduceLROnPlateau(mode="min", factor=0.5, patience=3)` |
| Gradient clipping | `clip_grad_norm_(5.0)` |
| Dropout | 0.2 |
| LSTM units | 128 → 64 |
| Dense units | 64 |

### 9.4 Tuning: NOT done

**No hyperparameter search exists in this repository.** There is no grid, no random search, no
Optuna, no sweep script, and no untuned-baseline comparison. Every value above is inherited
wholesale from v1.

The reason is stated explicitly and is legitimate as far as it goes (`config.py:139`): *"Training
— identical to v1 so the comparison stays honest."* v2 changes the **data and features** (47 → 84)
and holds the model and recipe fixed so the improvement is attributable. That is a valid
experimental control. **It is not evidence these are good hyperparameters**, and the README should
not be read as claiming otherwise.

**What the training logs reveal, and it is not reassuring:**

| Model | Epochs run | **Best epoch** | At best epoch: train / val | val÷train | Val loss after the optimum |
|---|---|---|---|---|---|
| `day` | 25 | **8** | 0.021878 / 0.008973 | **0.41×** | 0.008973 → 0.009806 (**+9.3%**) |
| `week` | 25 | **1** | 0.056000 / 0.038701 | **0.69×** | 0.038701 → 0.078342 (**+102.4%**) |
| `month` | 25 | **6** | 0.002099 / 0.021366 | **10.18×** | 0.021366 → 0.026309 (**+23.1%**) |

Two things make the raw ratio a poor overfitting metric here, both of which make the *training*
task harder than the validation task: **dropout 0.2 is active in training and disabled in eval**,
and **`FORECAST_NOISE` is injected into the train split only**. A val÷train ratio below 1
therefore does not indicate underfitting. **The reliable signal is the validation trajectory** —
the last column.

- **All three ran exactly 25 epochs** — the `MIN_EPOCHS` floor. Early stopping never fired
  *before* it, so `PATIENCE = 8` was inert and the floor decided the budget. Roughly **35 of the
  59 training minutes** produced weights the best-state restore then discarded. **Fixed
  2026-08-09: `MIN_EPOCHS` is now 1**, so patience governs.
- **The deployed checkpoints are not the overtrained weights.** `train.py:172,180` snapshots
  `best_state` at the best validation epoch and restores it before saving, so the artifacts hold
  epoch 8 / 1 / 6 — not epoch 25.
- **Overfitting severity ranks exactly by horizon length**, and the cause is structural.
  Consecutive windows overlap almost completely (a `week` window shares 167 of its 168 hours with
  the next), so the number of *independent* target observations is far below the window count:

  | Model | Windows | Independent targets | Params : independent | Observed |
  |---|---|---|---|---|
  | `day` | 391,680 | 731 × 180 = **131,580** | **1.2 : 1** | healthy (+9.3%) |
  | `week` | 388,800 | 104 × 180 = **18,792** | **8.7 : 1** | severe (+102.4%) |
  | `month` | 388,800 | 24 × 180 = **4,392** | **37 : 1** | worst gap (10.18×) |

  163,522 parameters against 4,392 independent monthly totals. `day` generalises for a structural
  reason, not luck — and **capacity reduction for `week`/`month` is the fix that addresses the
  cause**. This arithmetic does not change when the synthetic targets are replaced with real ones,
  which makes it the one model change worth doing before the data swap.
- **It is overfitting, not distribution shift** (`train --diagnose`, 2026-08-09). Tracing test
  loss per epoch on `week`: train 0.056 → 0.0024, validation 0.0387 → 0.0728 (1.9×), test
  0.0111 → 0.0454 (**4.1×**). Both held-out sets degrade monotonically from epoch 2, so the
  rising validation loss is variance rather than the model specialising away from the monsoon.
  The *level* difference between validation and test (0.039 vs 0.011) is the seasonal difficulty
  gap; the *rise in both* is overfitting. Trace in
  `artifacts/reports/diagnostic_history_v2_week.json`.
- **The week model's best epoch is 1.** Its restored weights are from the *first* epoch; 24
  subsequent epochs made validation strictly worse. In effect the deployed week model is barely
  trained, and that is not a bug in the checkpointing — `best_state` restoration worked exactly as
  designed. It is a signal the recipe is wrong for this horizon.
- **Train loss ends 21× and 71× below validation loss** for week and month. That is severe
  overfitting in loss space, and it is masked in [§10](#10-results) because test happens to fall
  in the easy season.

**Recommended tuning, in priority order:**

1. **`MIN_EPOCHS`** — remove or lower it. Forcing 25 epochs past a best-at-epoch-1 wastes compute
   and, worse, hides the problem.
2. **Dropout and weight decay** — 0.2 dropout and *zero* weight decay against a 21–71× train/val
   gap. Try 0.3–0.5 and `weight_decay=1e-4`.
3. **Learning rate** — best-at-epoch-1 on the week model suggests 1e-3 is too high for that
   horizon.
4. **`FORECAST_NOISE`** — currently unjustified constants (0.12 / 0.35). Derive them from actual
   Open-Meteo forecast error at 24 h and 168 h lead, then tune.
5. **Window length** — 168 h for both the 168 h and 720 h horizons is untested; the month model
   may want more context or a coarser resampling.
6. **Model capacity** — 163,522 parameters is unvalidated in either direction. A
   gradient-boosting baseline would tell you whether the LSTM earns its keep at all.

---

## 10. Results

> ⚠️ **Metrics below are in kWh** (predictions are inverse-transformed and capacity-multiplied
> before scoring — see [§8.4](#84-is-the-output-inverse-transformed)). ⚠️ **They are computed on
> synthetic energy targets generated from formulas whose every deterministic term is an input
> feature** ([§2.6](#26-demo-status-the-energy-targets-are-synthetic)), and the
> **test split is the easy dry season while validation is monsoon**
> ([§2.5](#25-split)). Read `skill`, not `accuracy`.

Produced by `python -m src.evaluate --splits train validation test`.

### 10.1 Day model — 72 h window → 24 h horizon

| Split | Head | MAE (kWh) | RMSE (kWh) | R² | WAPE % | Acc % | Baseline MAE (kWh) | **Skill** | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| train (391k) | cons | 0.282 | 0.383 | 0.989 | 2.83 | 97.17 | 0.483 | **+0.417** | beats |
| validation (64k) | cons | 0.266 | 0.353 | 0.986 | 2.95 | 97.05 | 0.417 | **+0.362** | beats |
| **test (42k)** | **cons** | **0.289** | **0.385** | **0.983** | **3.13** | **96.87** | **0.438** | **+0.340** | beats |
| train | prod | 0.431 | 1.056 | 0.991 | 1.94 | 98.06 | 1.509 | **+0.714** | beats |
| validation | prod | 0.650 | 0.975 | 0.982 | 5.51 | 94.49 | 2.705 | **+0.760** | beats |
| **test** | **prod** | **0.601** | **1.417** | **0.979** | **2.72** | **97.28** | **1.514** | **+0.603** | beats |

### 10.2 Week model — 168 h window → 168 h horizon

| Split | Head | MAE (kWh) | RMSE (kWh) | R² | WAPE % | Acc % | Baseline MAE (kWh) | **Skill** | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| train (388k) | cons | 1.953 | 2.823 | 0.987 | 2.80 | 97.20 | 2.466 | **+0.208** | beats |
| validation (61k) | cons | 1.640 | 2.131 | 0.989 | 2.59 | 97.41 | 1.090 | **−0.504** | **LOSES** |
| **test (39k)** | **cons** | **1.735** | **2.447** | **0.985** | **2.70** | **97.30** | **1.871** | **+0.072** | beats |
| train | prod | 4.593 | 6.947 | 0.992 | 2.97 | 97.03 | 12.308 | **+0.627** | beats |
| validation | prod | 13.845 | 18.245 | **0.854** | **16.05** | **83.95** | 20.977 | **+0.340** | beats |
| **test** | **prod** | **5.252** | **7.691** | **0.986** | **3.38** | **96.62** | **11.087** | **+0.526** | beats |

### 10.3 Month model — 168 h window → 720 h horizon

| Split | Head | MAE (kWh) | RMSE (kWh) | R² | WAPE % | Acc % | Baseline MAE (kWh) | **Skill** | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| train (388k) | cons | 2.768 | 3.623 | 0.999 | 0.93 | 99.08 | 19.058 | **+0.855** | beats |
| validation (61k) | cons | 4.260 | 5.896 | 0.996 | 1.56 | 98.44 | 6.173 | **+0.310** | beats |
| **test (39k)** | **cons** | **5.009** | **7.183** | **0.993** | **1.85** | **98.15** | **14.269** | **+0.649** | beats |
| train | prod | 7.378 | 10.134 | 0.999 | 1.13 | 98.87 | 75.013 | **+0.902** | beats |
| validation | prod | 45.622 | 56.568 | **0.927** | **10.94** | **89.06** | 87.075 | **+0.476** | beats |
| **test** | **prod** | **27.591** | **35.589** | **0.984** | **4.06** | **95.94** | 48.984 | **+0.437** | beats |

### 10.4 Interpreting the gap

**Train → test accuracy gaps look healthy:** +0.30 / +0.77 (day), −0.10 / +0.42 (week), +0.93 /
+2.93 pt (month). By that measure the fit is fine.

**That measure is misleading, for three reasons.**

1. **Loss space tells a different story.** Measured at each model's best epoch, `month` sits at a
   **10.18×** val÷train gap, and validation loss rose **+102.4%** (`week`) and **+23.1%**
   (`month`) over the epochs that followed. Tracing test loss per epoch confirms genuine
   overfitting rather than seasonal shift (see §9.4). The accuracy-gap view hides all of it,
   because the checkpoints hold best-epoch weights and WAPE averages the tail that MSE squares.
2. **Validation, not test, is the honest hold-out.** Validation is monsoon; test is the dry
   season. Look at `prod_week`: **83.95% on validation vs 96.62% on test**, and R² 0.854 vs 0.986.
   Same model, same code — different season. The test numbers are the model's best case.
3. **`cons_week` loses to the naive baseline on validation** (skill **−0.504**) while beating it
   on test (+0.072). A head whose skill sign flips between hold-outs has not demonstrated skill.
   Its test margin — MAE 1.735 vs baseline 1.871, ~7% — is thin.

**Honest verdict:** the day model is genuinely good on this data (skill +0.34 / +0.60, consistent
across all three splits). The month model is good on consumption. **The week model is not
established**, and the month production head's validation skill (+0.476 at 89.06% accuracy)
should be quoted, not its test figure.

### 10.5 Where the model fails

| Condition | Evidence |
|---|---|
| **Monsoon solar** | `prod_week` 96.62% → 83.95%, `prod_month` 95.94% → 89.06% moving from dry test to monsoon validation |
| **Week consumption** | Loses to persistence on validation (skill −0.504) |
| **Reconstructed irradiance** | `prod_day` 97.28% → 87.00%, skill +0.603 → **−0.899** under Google-shaped inputs ([§3.6](#36-what-switching-to-google-actually-costs)) |
| **Season-mismatched history** | Serving a December feed against August weather gave day production **20.5 kWh/day against a real August of 9.75–11.92** — ~2× high. The month head was correct (11.7), because past ~day 10 it uses climatology rather than the window. |
| **Unseen users** | Not measured at all — every user is in every split |
| **Long-horizon shape** | Not a failure but a limit: all heads emit cumulative totals, never an hourly curve |

Forecast-lead error, by contrast, costs almost nothing: `--realistic-forecasts` moves test
accuracy by **0.03–0.4 points**, because the models were trained with `FORECAST_NOISE` injected.
The models are robust to an *imperfect forecast* and fragile to a *reconstructed input feature*.

### 10.6 Baseline comparison

`evaluate.window_baselines` reconstructs a naive forecast from each window's own history — the
`baseline MAE` column above:

| Horizon | Naive rule |
|---|---|
| `day` | Sum of the **last 24 h** |
| `week` | Sum of the **last 168 h** |
| `month` | Window's mean hourly rate × 720 |

The month baseline is deliberately weak (a 168 h window extrapolated 720 h), which inflates month
skill; the day and week baselines are strong persistence rules and are the ones to trust.

**No residual plots, error-distribution analysis, or per-segment breakdown exist in the code.**
Per-user and per-season breakdowns would be the highest-value additions — the season effect above
was found by reading split dates, not by any analysis the repo performs.

---

## 11. End-to-end workflow

| # | Step | File / function | Input | Output | Stored at |
|---|---|---|---|---|---|
| 1 | Fetch ERA5 weather | `build_training_dataset.py:83` | 8 lat/lon, 2023-01-01→2024-12-31 | 14 hourly vars × 8 zones | in memory |
| 2 | Derive API field set | `weather.derive_api_columns` | ERA5 vars | 14 `WEATHER_API` columns | in memory |
| 3 | Solar geometry & PV physics | `physics.solar_position`, `clear_sky_ghi`, `plane_of_array`, `cell_temperature` | timestamp, lat/lon, tilt | elevation, azimuth, clear-sky, POA, cell temp | in memory |
| 4 | Synthesise 100 users | `build_training_dataset.py:160–180` | RNG seed 42 | profiles | in memory |
| 5 | **Synthesise energy** | `synth_consumption`, lines 300–322 | profile, weather, POA | `energy_consumed_kwh`, `solar_generation_kwh` | in memory |
| 6 | Energy flows, calendar, cyclic | `feature_math.add_energy_flows`, `add_cyclic_encodings` | meter + calendar | 5 flow + 6 cyclic cols | in memory |
| 7 | History features | `feature_math.add_history_features` | meter, per user | 16 lag/rolling cols | in memory |
| 8 | Forward weather aggregates | `feature_math.add_forecast_features` | weather, per user | 8 `fcst_*` cols | in memory |
| 9 | Targets | `feature_math.add_targets` | meter, per user | 9 `target_*` cols | in memory |
| 10 | Assign split | `build_training_dataset.py:348` | timestamp vs `TRAIN_END` | `split` column | in memory |
| 11 | Write dataset | `build_training_dataset.py` | all of the above | 3,157,920 × 96 | `data/training/greencashx_training_dataset.csv` |
| 12 | Load frame | `dataset.load_frame` | the CSV | float32 frame, sorted | in memory |
| 13 | **Fit preprocessors (train only)** | `dataset.fit_preprocessors` ← `train.py:223` | train split | 1 feature scaler, 1 encoder, 6 target scalers | `artifacts/preprocessing_v2/*.pkl` |
| 14 | Build matrix | `dataset.build_matrix` | frame + scaler + encoder | `(n_rows, 84)` float32 | in memory |
| 15 | Index windows | `dataset.window_index` | valid mask, user ids | `starts`, `target_rows` | in memory |
| 16 | Train | `train.train_model` | `WindowDataset` | best weights + history | `artifacts/models/energy_prediction_model_v2_{kind}.pt`, `training_history_v2_{kind}.json` |
| 17 | Evaluate | `evaluate.score_split` | checkpoint + split | kWh metrics + skill | `artifacts/reports/evaluation_report_v2_{kind}[_google][_noisyfcst].json` |
| 18 | **Serve — fetch live weather** | `weather.OpenMeteoProvider.hourly` / `HybridProvider` | lat/lon, span | hourly weather + irradiance | in memory |
| 19 | Serve — build window | `live_features.build_window_frame` | feed + profile + weather | `(window, 84+)` raw frame | in memory |
| 20 | Serve — verify | `predict.verify_forecast_columns`, `verify_feature_contract`, `live_features._verify_window` | window, checkpoint | pass or raise | — |
| 21 | Serve — infer | `predict.predict_from_window` | `(1, window, 84)` scaled | `(2,)` scaled | in memory |
| 22 | **Serve — to kWh** | `units.inverse_scale` → `production_to_kwh` → `apply_consumer_guard` | scaled output | `Forecast` in kWh | JSON on stdout / HTTP body |

```mermaid
flowchart TD
    subgraph BUILD["Data collection — tools/build_training_dataset.py"]
        A1["Open-Meteo ERA5 archive<br/>archive-api.open-meteo.com/v1/archive<br/>8 zones x 2 years"] --> A2["derive_api_columns<br/>14 WEATHER_API fields"]
        A2 --> A3["physics.py<br/>solar position, clear-sky,<br/>POA, cell temperature"]
        A4["RNG seed 42<br/>100 synthetic profiles"] --> A5
        A3 --> A5["SYNTHESISE ENERGY<br/>synth_consumption + PV physics<br/>+ shading + outage + noise"]
        A5 --> A6["feature_math.py<br/>flows, cyclic, lags,<br/>fcst aggregates, targets"]
        A6 --> A7["split by TRAIN_END<br/>2024-06-30"]
        A7 --> CSV[("greencashx_training_dataset.csv<br/>3,157,920 x 96 — 1.8 GB")]
    end

    subgraph TRAIN["Training — src/train.py"]
        CSV --> B1["dataset.load_frame<br/>float32"]
        B1 --> B2["fit_preprocessors<br/>TRAIN SPLIT ONLY"]
        B2 --> PKL[("preprocessing_v2/*.pkl<br/>feature scaler, encoder,<br/>6 target scalers")]
        B1 --> B3["build_matrix -> (n, 84)<br/>window_index, STRIDE 6"]
        PKL --> B3
        B3 --> B4["EnergyLSTM 163,522 params<br/>masked_multihead_mse<br/>Adam 1e-3, 25 epochs"]
        B4 --> CKPT[("energy_prediction_model_v2_<br/>{day,week,month}.pt")]
    end

    subgraph EVAL["Evaluation — src/evaluate.py"]
        CKPT --> C1["score_split per split"]
        PKL --> C1
        C1 --> C2["inverse_scale + production_to_kwh"]
        C2 --> C3["MAE / RMSE / R2 / WAPE / SKILL<br/>ALL IN kWh"]
        C3 --> RPT[("evaluation_report_v2_*.json")]
    end

    subgraph SERVE["Serving — src/predict.py, src/serve.py"]
        D0["Meter feed<br/>240 h day / 336 h week+month<br/>gap-free"] --> D2
        D1["Open-Meteo forecast API<br/>OR google-hybrid"] --> D2["live_features.build_window_frame<br/>physics.py + feature_math.py<br/>SHARED with the builder"]
        D2 --> D3{"GUARDS<br/>history length<br/>fcst not NaN<br/>feature contract"}
        D3 -->|"fail"| D4["422 / 503 / 500"]
        D3 -->|"pass"| D5["build_matrix -> (1, window, 84)"]
        PKL --> D5
        CKPT --> D6
        D5 --> D6["EnergyLSTM -> (2,) SCALED"]
        D6 --> D7["units.inverse_scale<br/>production_to_kwh x capacity<br/>apply_consumer_guard<br/>clip at 0"]
        D7 --> D8[["Forecast JSON — kWh"]]
    end

    style A5 fill:#7f1d1d,color:#fff
    style B2 fill:#065f46,color:#fff
    style D7 fill:#065f46,color:#fff
    style D3 fill:#78350f,color:#fff
    style CSV fill:#1e3a5f,color:#fff
    style PKL fill:#1e3a5f,color:#fff
    style CKPT fill:#1e3a5f,color:#fff
```

---

## 12. Repository structure

```
G:\LSTM\LSTM-v2\
├── src/
│   ├── config.py                  84-feature schema, 3 model specs, hyperparameters,
│   │                              CATEGORICAL_VOCABULARY, WEATHER_TRAINING_RANGE
│   ├── physics.py                 SINGLE SOURCE OF TRUTH for solar geometry, clear-sky GHI,
│   │                              POA, cell temp, cloud→GHI, Erbs. Imported by builder AND serving
│   ├── feature_math.py            SHARED derived columns: lags, rolling, fcst aggregates,
│   │                              cyclic, energy flows, forward_sum, targets
│   ├── calendar_features.py       is_peak_hours / is_weekend / is_holiday, recovered from the data
│   ├── model.py                   EnergyLSTM + masked_multihead_mse + count_parameters
│   ├── dataset.py                 load_frame, fit_preprocessors, build_matrix, WindowDataset, prepare
│   ├── train.py                   training loop, early stopping, --benchmark
│   ├── evaluate.py                per-split kWh metrics and skill; --weather-source google
│   ├── provider_parity.py         rebuilds weather features as Google would, to MEASURE the cost
│   ├── units.py                   THE kWh BOUNDARY: inverse_scale, per-kWp→kWh, consumer guard
│   ├── live_features.py           meter feed + profile + weather → one model-ready window
│   ├── weather.py                 OpenMeteo / Google / Hybrid providers, key handling, range clamp
│   ├── predict.py                 checkpoint loading, contract verification, per-user Forecast, CLI
│   └── serve.py                   FastAPI: /health, /forecast/{kind}, /forecast
├── tools/
│   ├── build_training_dataset.py  builds the 1.8 GB CSV (needs data/raw/ — ABSENT)
│   ├── fit_cloud_attenuation.py   refits CLOUD_ATTENUATION_A/B on the train split
│   ├── make_example_user.py       writes a runnable site.json + feed.csv (synthetic)
│   ├── export_user_feed.py        exports a REAL dataset user to the live-serving format
│   └── check_google_weather.py    live Google API audit: pagination, fields, units, latency
├── data/
│   ├── raw/                       ABSENT — consumer_readings.csv, prosumer_readings.csv,
│   │                              user_profiles.csv. Required only to rebuild the dataset.
│   └── training/
│       └── greencashx_training_dataset.csv    3,157,920 × 96, 1.796 GB
├── artifacts/
│   ├── preprocessing_v2/
│   │   ├── scaler_v2.pkl              feature StandardScaler (63 numerical cols)
│   │   ├── encoder_v2.pkl             OneHotEncoder (4 categoricals → 12 cols)
│   │   ├── target_scaler_v2.pkl       6 target StandardScalers (3 horizons × 2 heads)
│   │   └── feature_config_v2.pkl      final_feature_order — THE CONTRACT
│   ├── models/
│   │   ├── energy_prediction_model_v2_{day,week,month}.pt    weights + feature_names + metadata
│   │   └── training_history_v2_{day,week,month}.json         per-epoch loss, lr, seconds
│   └── reports/
│       └── evaluation_report_v2_{day,week,month}[_google][_noisyfcst].json
├── .secrets/
│   ├── .gitignore                 contains "*" — the key can never be committed
│   └── google_weather_api_key.txt Google API key, one line (NOT in version control)
├── examples/                      generated by make_example_user.py — synthetic feed + profile
├── users/<user_id>/               generated by export_user_feed.py — real user, shifted timestamps
├── logs/                          training and evaluation logs
├── SERVING.md                     serving-path reference: providers, guards, §5.1 accuracy cost
├── RUN_COMMANDS.txt               every command, verified by execution
└── README.md                      this file
```

---

## 13. Reproducing this

### 13.1 Environment

```powershell
cd G:\LSTM\LSTM-v2
G:\LSTM\venv\Scripts\python.exe --version        # Python 3.13.5
G:\LSTM\venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# 2.11.0+cu128 True
```

**There is no `requirements.txt` or `pyproject.toml` in the repository** — see
[§15](#15-️-needs-confirmation). Imports observed across the code:

| Package | Version in this environment | Used for |
|---|---|---|
| `torch` | 2.11.0+cu128 | model, training, inference |
| `numpy` | — | everywhere |
| `pandas` | — | frames, resampling, groupby |
| `scikit-learn` | — | `StandardScaler`, `OneHotEncoder` |
| `joblib` | — | persisting preprocessors |
| `fastapi`, `uvicorn` | **not installed** | HTTP layer only |

CPU-only works (`--device cpu`) but will be far slower than the measured 58.8 min.

### 13.2 API keys

| Env var | Needed for | How to obtain |
|---|---|---|
| *(none)* | Open-Meteo, the default path | — |
| `GOOGLE_WEATHER_API_KEY` | `--provider google` / `google-hybrid` only | Google Maps Platform console, enable the Weather API |

Alternative to the env var: write the key as the only line of
`.secrets/google_weather_api_key` (or `...key.txt`). Optional:
`ENERGY_HOLIDAY_FILE` → a JSON array of `YYYY-MM-DD` for movable holidays after 2024.

### 13.3 Offline capability

| Task | Offline? |
|---|---|
| Train, evaluate | **Yes** — reads the committed CSV only |
| `predict --from-dataset` | **Yes** — no API call |
| `predict --readings/--profile` | **No** — a live weather call is mandatory |
| Rebuild the dataset | **No**, and also blocked: `data/raw/` is absent |

### 13.4 Commands, in order

```powershell
cd G:\LSTM\LSTM-v2

# 0. OPTIONAL — rebuild the dataset. BLOCKED: data/raw/ is absent in this tree.
#    ~30 min of API calls once the raw inputs are restored.
G:\LSTM\venv\Scripts\python.exe tools\build_training_dataset.py --new-mumbai 100

# 1. Time check — trains nothing, ~90 s
G:\LSTM\venv\Scripts\python.exe -m src.train --benchmark

# 2. Train all three. Measured 58.8 min (day 13.3 / week 21.9 / month 23.6) on an RTX 2060 SUPER.
#    Writes preprocessors BEFORE epoch 1, then 3 checkpoints + 3 history files.
#    WARNING: overwrites existing checkpoints with no prompt and no versioning.
G:\LSTM\venv\Scripts\python.exe -m src.train

# 3. Evaluate — train / validation / test, ~12 min. All metrics in kWh.
G:\LSTM\venv\Scripts\python.exe -m src.evaluate --splits train validation test

# 4. Measure what the Google provider costs, ~1 min (no API call — it is simulated)
G:\LSTM\venv\Scripts\python.exe -m src.evaluate --splits test --weather-source google

# 5. Smoke test on a real user, no API involved. Prints predicted + actual + baseline + error %.
G:\LSTM\venv\Scripts\python.exe -m src.predict --kind day --user USR_P_M001 --from-dataset --compare

# 6. Consumer guard — production MUST be 0.0
G:\LSTM\venv\Scripts\python.exe -m src.predict --kind month --user USR_C_M060 --from-dataset
```

Expected output at step 3 is the tables in [§10](#10-results); at step 5, the
`USR_P_M001` row of [§8.7](#87-sanity-check--actual-vs-predicted-real-kwh).

### 13.5 Inference on a single new sample

```powershell
# a) generate a runnable synthetic pair (nothing ships one)
G:\LSTM\venv\Scripts\python.exe tools\make_example_user.py --out examples

# b) OR export a real dataset user (real meter shape; timestamps shifted so live weather reaches it)
G:\LSTM\venv\Scripts\python.exe tools\export_user_feed.py --user USR_P_M014

# c) forecast — LIVE weather, result in kWh
G:\LSTM\venv\Scripts\python.exe -m src.predict --kind day --user USR_P_M014 `
    --readings users\USR_P_M014\feed.csv --profile users\USR_P_M014\site.json
```

```json
{
  "user_id": "USR_P_M014", "horizon": "day", "horizon_hours": 24,
  "anchor": "2026-08-08 19:00:00",
  "period_start": "2026-08-08 20:00:00", "period_end": "2026-08-09 19:00:00",
  "consumption_kwh": 7.459, "production_kwh": 20.505,
  "is_prosumer": true, "unit": "kWh"
}
```

**stdout is pure JSON; logs go to stderr**, so this works:

```powershell
$f = G:\LSTM\venv\Scripts\python.exe -m src.predict --kind day --user USR_P_M014 `
    --readings users\USR_P_M014\feed.csv --profile users\USR_P_M014\site.json 2>$null | ConvertFrom-Json
$f.production_kwh
```

> ⚠️ **`export_user_feed.py` shifts timestamps**, which pairs the user's real December load with
> today's August weather. Day and week production come back **~2× too high** as a result
> ([§10.5](#105-where-the-model-fails)). Use it to test the live path, never to judge accuracy.

HTTP layer:

```powershell
G:\LSTM\venv\Scripts\python.exe -m pip install fastapi uvicorn
G:\LSTM\venv\Scripts\python.exe -m uvicorn src.serve:app --port 8000
curl localhost:8000/health
curl -s -X POST localhost:8000/forecast -H "Content-Type: application/json" -d "@body.json"
```

`body.json` = `{"profile": {...}, "readings": [{"timestamp": ..., "energy_consumed_kwh": ...,
"solar_generation_kwh": ...}], "provider": "open-meteo"}`. **422** = insufficient/holed history,
**503** = weather unavailable, **500** = feature-contract violation. Models load once at startup.
**No auth, no rate limiting** — do not expose this port as-is.

---

## 14. Limitations and next steps

### 14.1 Do not use this for

- **Anything financial or contractual on real households.** The targets are synthetic
  ([§2.6](#26-demo-status-the-energy-targets-are-synthetic)); the reported accuracy
  does not transfer to real meters.
- **Hourly dispatch, peak-shaving, or load-shape decisions.** Every head emits a cumulative
  total. A 720 h number says nothing about which day or hour peaks.
- **Any location outside Mumbai/Pune/Nagpur.** 39 coordinates, 8 weather series, one climate.
- **New customers.** Cold-start accuracy is unmeasured because every user is in every split.
- **Monsoon solar planning on the strength of the test numbers.** Use the validation figures:
  `prod_week` 83.95%, `prod_month` 89.06%.
- **Google-provider serving for day or week production.** `prod_day` skill is **−0.899** — worse
  than a one-line rule.

### 14.2 Assumptions that could break

| Assumption | Break condition |
|---|---|
| Open-Meteo stays free and available | ToS change, commercial-tier enforcement, outage (no caching, no fallback provider) |
| `visibility_km` ≤ 10 | Already broken by Google (flat 16); clamped, not fixed |
| `thunderstorm_probability_pct` ≤ 60 | Already broken by live Open-Meteo (90); clamped, not fixed |
| Gap-free hourly feeds | Real DISCOM feeds drop out and meters reset. **No missing-data machinery — gaps are rejected, not repaired.** |
| Holiday calendar | Exact dates only for 2023–24; movable holidays (Holi, Eid, Diwali) cannot be computed. Warns and falls back to 5 fixed dates. |
| Training data ends 2024-12-31 | Distribution shift in tariffs, appliance mix, panel degradation |
| `CLOUD_ATTENUATION_A/B` are global constants | Demonstrably seasonal — bias flips sign across splits |
| One scaler shape | `units.inverse_scale` hand-rolls the `StandardScaler` affine; swapping to `MinMaxScaler` breaks it silently |

### 14.3 Prioritized improvements

1. **Validate on real meter data.** Everything else is secondary. Until the models are scored
   against measured consumption and generation, the headline metrics measure formula inversion.
2. **Fix the training recipe for the week model.** Best epoch = 1 and a 21× train/val loss gap.
   Remove `MIN_EPOCHS`, add weight decay, raise dropout, lower the LR for that horizon.
3. **Add a gradient-boosting baseline.** No non-LSTM model is compared anywhere. If LightGBM on
   the same 84 features matches this, the LSTM is not earning its complexity.
4. **Hold out by user *and* by time.** A locality- or user-disjoint split is the only way to
   measure cold start, which is the actual production case for a growing customer base.
5. **Report validation alongside test everywhere**, or re-split so the hold-out spans a full year.
   The current test split is a single easy season.
6. **Feature ablation.** 84 features, zero importance analysis. Start with `battery_level_kwh`,
   the four derived weather fields, and `household_size`/`panel_tilt_deg`.
7. **Missing-data handling.** Rejection is the right default but insufficient for real feeds.
8. **Cache weather on rounded lat/lon.** Up to 32 users share a coordinate; a short-TTL cache cuts
   most calls and is the difference between fitting the free tier and not.
9. **Move the negative clip into `units.py`** so evaluation and serving agree
   ([§8.7](#87-sanity-check--actual-vs-predicted-real-kwh)).
10. **If Google becomes mandatory, retrain on Google-shaped features** rather than adding more
    physics — a consistent transform is learnable.
11. **Auth and rate limiting on `serve.py`** before any exposure.
12. **Derive `FORECAST_NOISE` empirically** from real Open-Meteo forecast error at 24 h and 168 h.

---

### 14.4 Known issues, and why each one is currently hard to fix

Every issue below is real and reproducible. Most are **deliberately not fixed**, and the reason is
almost always one of three things:

1. **The targets are synthetic and are being replaced** ([§2.6](#26-demo-status-the-energy-targets-are-synthetic)).
   Anything tuned against them is tuned against `synth_consumption()` and a PV physics block.
   Work whose conclusion depends on the *error structure* of the data will not survive the swap.
2. **`data/raw/` is absent**, so the dataset cannot be rebuilt. Any fix that needs a new
   `split` definition, a new target column, or new users is blocked at the source.
3. **Only 5 of 12 months are evaluated**, so there is no trustworthy signal to optimise against
   or to verify a fix with.

#### In scope against the current model

Changes whose justification is *structural* — it stays true when the synthetic targets are
replaced with real ones:

| Change | Status | Why it is safe to do now |
|---|---|---|
| **Serving-side irradiance calibration** — the builder scaled GHI/DNI/DHI by `MONTHLY_IRRADIANCE_CALIBRATION`, `weather.py` did not | **FIXED 2026-08-18** | Pure train/serve parity, unrelated to the targets being synthetic. Live monsoon irradiance was arriving **1.80× brighter than training** (measured: raw ERA5 Pune Aug 2024 387.4 W/m² vs training CSV 215.8 W/m²), and irradiance is the strongest driver of the production head. Day and week production fell **−27%** on the fix. The constant now lives in `physics.py` and is shared by both paths. See [CHANGELOG.md](CHANGELOG.md). |
| **Irradiance columns added to `WEATHER_TRAINING_RANGE`** | **done 2026-08-18** | `clamp_to_training_range` covered only the 14 `WEATHER_API` fields, so the guard built for train/serve drift had a hole exactly where the most influential features live. Nothing warned for the entire life of the serving path. |
| `MIN_EPOCHS` 25 → 1 | **done** | Pure waste removal: 24 of `week`'s 25 epochs produced weights the best-state restore discarded. Correct under any dataset. |
| **Per-head models for `week`** — production specialist | **ADOPTED 2026-08-09** | The one change that worked. Production and consumption want opposite capacity, so they get separate models. Monsoon production +1.58 pt (August **+4.94 pt**), consumption bit-identical. See below. |
| `week` retuning within one model — capacity, weight decay, dropout, learning rate | **fully explored, ALL REJECTED** | Four configs tried. The best fixed the overfitting and improved monsoon production (+2.84 pt) but flipped `cons_week` from beating its baseline to losing to it. The two heads want opposite capacity — see below. Reverted; config overrides commented out. |
| `units.clip_non_negative` on both paths | **done — measured as a no-op** | `predict` clipped at 0, `evaluate` did not. Now consistent, but every metric is identical to 3 dp: the models never emit a negative prediction on either split. Kept as a defensive guard, not claimed as an improvement. |
| Per-horizon `MODEL_ARCH` override | **done** | Infrastructure; `day` and `month` are untouched. |
| Documentation corrections | **done** | §9.4/§10.4 carried an invalid comparison (final train loss vs best val loss). |
| Open-Meteo commercial plan + attribution | **open** | A licensing obligation, unrelated to model quality ([§3.7](#37-commercial-use-and-licensing--action-required)). |
| Move the negative clip into `units.py` | **open** | A 3-line consistency fix; `predict` clips at 0, `evaluate` does not. |

#### Out of scope against the current model

| Issue | What it costs | Why fixing it now is a problem | Unblocked by |
|---|---|---|---|
| **Synthetic targets** — every deterministic term of both generators is an input feature | R² 0.984–0.999 and 96–99% accuracy substantially measure formula inversion, not forecasting | Cannot be fixed, only replaced. Every accuracy-improving change made now is validated against a formula. | Real metered data |
| **7 of 12 months never evaluated.** December is **720 of 42,480** test windows (1.7%) because the NaN contract drops the last 720 h per user — the test split is effectively Oct–Nov | You cannot claim year-round performance at all | Needs a new `split` definition, which needs a dataset rebuild | `data/raw/` restored |
| **Validation is monsoon, test is dry season** — `prod_week` scores 83.95% vs 96.62% from the same weights | Headline test numbers are the model's best case | Re-splitting to put monsoon in test would leave validation dry-only and make early stopping **blind** to the hard regime. With 2 years and one usable monsoon you can have it in validation or test, not both | More years of data, or rolling-origin CV (4 training runs) |
| **`month` is data-bound, not capacity-bound.** Train loss fell 145× while both held-out losses stayed flat within ±10% | Its monsoon gap (validation 2.4× test) is not fixable by architecture | Only 4,392 independent monthly totals exist (24 non-overlapping months × 180 users). No regularisation or capacity change adds information | More years of data |
| **`cons_week` loses to the naive baseline** in 4 of 6 measured months (MAE 1.677 vs 1.397 kWh, 16.7% worse) | A served head that is beaten by a one-liner | The two months it *wins* are dry-season, and the 7 unmeasured months are mostly dry — the 16.7% edge may narrow or reverse across a full year. Acting now repeats the seasonal-sampling error | Full-year evaluation |
| **Cold start unmeasured** — all 180 users appear in all three splits | Accuracy on a new customer is unknown, and that is the production case for a growing base | Needs a user- or locality-disjoint split, i.e. a rebuild | `data/raw/` restored |
| **Clear-sky ratio target** would make seasonal amplitude arithmetic instead of learned | Would likely help monsoon week/month production most | New target column, new target scalers, full retrain, plus a **third conversion in the serving path** — a new place for train/serve drift, which has already bitten this project twice. Large blast radius for a gain measured on synthetic seasonality | Real data, then re-measure whether the seasonal gap is still the binding problem |
| **No feature importance, no ablation, no non-LSTM baseline.** 84 features retained without evidence | LightGBM on the same features might match the LSTM, which would change the whole approach | Importance measured on synthetic targets would rank the *generator's* terms, not genuinely predictive features — an actively misleading result | Real data |
| **Google provider: no irradiance, 170 s/page** — `prod_day` skill +0.603 → **−0.899** | Google is unusable for day/week production, and 23 min per forecast | Not fixable by more physics. A locally refitted cloud→GHI curve recovered only ~2.3 points and does not generalise across seasons (bias flips sign: +1.5 / +83 / −21 W/m²). The real fix is retraining on Google-shaped features | A decision that Google is mandatory — otherwise use Open-Meteo |
| **`visibility_km` and `thunderstorm_probability_pct` arrive outside the training range** (16 km vs ≤10; 90 vs ≤60) | Clamped on 168/168 and 27/504 rows respectively | Clamping is a guard, not a fix. Correcting it properly means changing how `derive_api_columns` built those four fields, which changes the training data | Dataset rebuild |
| **Dataset cannot be rebuilt** — `data/raw/{consumer,prosumer}_readings.csv`, `user_profiles.csv` absent | Blocks every item above that needs a rebuild | The files are simply not in this tree | Restoring them |
| **Holiday calendar ends 2024** | Movable holidays (Holi, Eid, Diwali) fall back to 5 fixed dates and warn | Cannot be computed from a rule; needs an authoritative list | `ENERGY_HOLIDAY_FILE` |
| **No missing-data machinery** — gaps rejected, not repaired | Real DISCOM feeds drop out; those users get 422 instead of a forecast | Rejection is the *correct* default until there is real feed data to characterise the gap patterns against. Imputation tuned on gapless synthetic data would be guesswork | Real feeds |
| **No weather caching** | Every request refetches; up to 32 users share one coordinate | Genuinely easy, and the only reason it is not done is that it is not yet the bottleneck at demo scale | Nothing — do it before launch |
| **No auth, no rate limiting** on `serve.py` | Cannot be exposed publicly | Nothing blocking; it is unbuilt, not blocked | Nothing — do it before launch |
| **No `requirements.txt`/`pyproject.toml`** | Environment is not reproducible off this machine | Nothing blocking; needs a decision on whether to pin this environment exactly | A decision ([§15](#15-️-needs-confirmation) item 11) |
| **`FORECAST_NOISE = {24: 0.12, 168: 0.35}`** has no derivation in code | Training-time noise may not match real forecast error | Deriving it needs measured Open-Meteo forecast error at 24 h and 168 h lead — a data-collection exercise, not a code change | Logged forecast-vs-actual pairs |

#### `week` tuning, fully explored 2026-08-09 — and rejected on kWh evidence

Four configurations were tried. **None was adopted**, and the reason is a finding worth more than
the tuning would have been.

The winning-looking config (33,698 params, lr 1e-4, weight decay 1e-4, dropout 0.35) **did fix the
overfitting**: the optimum moved from epoch 1 to epoch 3, and test-loss degradation fell from
+353.9% to +23.2%. It was trained properly and scored in kWh:

| Head / split | Baseline 163,522 @ep1 | Tuned 33,698 @ep3 | |
|---|---|---|---|
| validation `prod_week` | 83.95% / skill +0.340 | **86.79% / +0.457** | **better** — +2.84 pt in monsoon |
| test `prod_week` | 96.62% / +0.526 | 96.37% / +0.492 | slightly worse |
| validation `cons_week` | −0.504 | **−0.977** | much worse |
| test `cons_week` | **+0.072** (beats baseline) | **−0.146** (LOSES) | **flipped to losing** |

**The two heads want opposite capacity.** Production is a noisy, weather-driven signal that
benefits from a smaller, heavily regularised network — especially in monsoon. Consumption over
168 h is nearly deterministic (base load × 168) and needs capacity to track a household's level
precisely; shrinking the network cost it enough to flip `cons_week` from beating persistence to
losing to it. A single multi-head model forces one setting on both, so every configuration tried
was a trade rather than a gain.

Rejected and reverted: checkpoint restored from `artifacts/models_backup_20260809/`, config
overrides commented out, baseline metrics verified to reproduce exactly. The rejected run's report
is kept as `evaluation_report_v2_week_RUNB_REJECTED.json`.

**The actionable conclusion is architectural, not a hyperparameter**: `week` would need
**separate models per head** — a small regularised production model and a larger consumption model
— or simply the naive baseline for consumption ([§6.1 of `SERVING.md`](SERVING.md)), which already
beats the model by 16.7%. Both are real options; neither is worth building against synthetic
targets.

#### The earlier capacity-only experiment — result, 2026-08-09

Run under `train --diagnose` so no checkpoint was written. Traces:
`diagnostic_history_v2_week_BASELINE_163k.json` and `diagnostic_history_v2_week.json`.

| | Baseline 163,522 | Reduced 33,698 |
|---|---|---|
| Params : independent weekly totals | 8.7 : 1 | 1.79 : 1 |
| Train loss collapse | 32× | 10× |
| Test loss rise from best | **+353.9%** | **+125.6%** |
| Production head, test rise | +613% | +218% |
| **Best epoch (selected on val)** | **1** | **1** |
| At best epoch — val / test | 0.03870 / **0.01109** | **0.03442** / 0.01444 |
| At best epoch — val_prod / test_prod | 0.07006 / **0.01251** | **0.05957** / 0.01722 |

**Pre-registered success criterion — "test loss stays flat or rises only slightly" — was not met.**

What it showed:

- **Overfitting is genuinely capacity-driven in part.** Test degradation fell from 354% to 126%,
  the production head from 613% to 218%. The params-to-independent-targets ratio is a real
  mechanism.
- **But the optimum is still epoch 1**, which was the point of the experiment. Capacity is not
  what pins it there. At 388,800 windows ÷ 512 batch = **759 Adam steps per epoch** against
  ~18,792 independent weekly totals, one epoch is already more optimisation than that much
  independent data supports — a smaller network reaches the same overfit point just as fast. The
  untested lever is a **lower learning rate** (1e-4), which would spread the approach over ~10
  epochs so early stopping could locate a good point rather than overshooting inside epoch 1.
- **Best-epoch quality is a trade, not a gain**: better on monsoon validation (−11% loss, −15% on
  the production head), worse on dry-season test (+30%, +38%).

**Not adopted.** The existing checkpoints were kept. The per-horizon override remains in
`config.py` so the experiment is reproducible, but `day` and `month` were never modified and
`week`'s trained weights were not replaced.

The honest conclusion is that `week`'s ceiling is the ~18,792 independent weekly totals, and no
hyperparameter setting fixes that.

#### Per-head models for `week` — ADOPTED, 2026-08-09

The four rejected single-model configs all failed the same way: fixing production broke
consumption. The fix is to stop asking one network to do both.

`config.PROD_SPECIALIST` defines an optional **production specialist** per horizon. When
`energy_prediction_model_v2_<kind>_prod.pt` exists, the production number comes from it and
consumption stays with the main model. Absent the file, every path behaves exactly as a
single-model setup — it is opt-in by file existence, and only `week` is configured (`day` beats
its baseline every month with one model; `month` is data-bound).

Specialist: 33,698 params, lr 1e-4, weight decay 1e-4, dropout 0.35, best epoch 4.

| | Single model | Per-head | |
|---|---|---|---|
| validation `prod_week` | 83.95% / skill +0.340 | **85.53% / +0.405** | **+1.58 pt, skill +19%** |
| test `prod_week` | 96.62% / +0.526 | 96.46% / +0.504 | −0.16 pt |
| `cons_week`, both splits | 97.41% / −0.504, 97.30% / +0.072 | **bit-identical** | **0** |

By month, the gain concentrates in the two months that needed it:

| Month | Before | After |
|---|---|---|
| **Jul** (worst) | 76.54% / +0.069 | **77.47% / +0.105** |
| **Aug** | 80.81% / **+0.031** | **85.75% / +0.281** |
| Sep / Oct / Dec | 88.97 / 95.95 / 96.12 | 88.65 / 95.49 / 95.76 (−0.3 to −0.5 pt) |
| Nov | 97.12% / +0.261 | 97.20% / +0.279 |

August production was statistically tied with the naive baseline (skill +0.031) and now beats it.
The small regressions are all in months that were already strong.

**Caveat on reproducibility.** A `--diagnose` run of the same config reached val 0.029998 at epoch
3; this run reached 0.033988 at epoch 4, and the predicted 86.79% came out as 85.53%. The only
difference was three splits versus two, which shifts each `WindowDataset`'s forecast-noise RNG
stream. **`week`'s optimum is sensitive to data-loading order**, so treat any single `week` figure
as approximate and expect variation across retrains. `day` (epoch 8) and `month` (epoch 6) sit in
flatter basins and are far less exposed.

Two bugs were found while wiring this, both fixed:

- `serve.py` documented that it loads models once, but `predict_from_window` called `load_model()`
  internally regardless — **every HTTP request was reading checkpoints off disk**. v1's §15 gap 7,
  quietly reopened. `predict_from_window`/`predict_live` now accept a preloaded
  `(main, specialist)` pair and `serve.Registry` supplies it.
- A `replace_all` patch put an undefined `preset` into `train_model`'s checkpoint dict, crashing
  training *after* all epochs completed. Caught because the follow-on evaluation produced numbers
  byte-identical to the baseline.

#### The short version

Against the current working model, **one model change survived scrutiny**: removing the
`MIN_EPOCHS` waste, because its justification is arithmetic (24 of 25 epochs discarded) and does
not depend on the targets being real.

**Hyperparameter tuning is exhausted; the architectural fix worked.** Four single-model `week`
configurations were trained and scored in kWh and all were rejected — every one traded consumption
for production. Splitting the heads into separate models **was adopted**: monsoon production +1.58
pt overall and **+4.94 pt in August**, with consumption bit-identical. The free candidate
(non-negative clipping) measured as a no-op. `day` needs nothing; `month` is data-bound.

What remains is not model work: no test suite, no batch prediction path, no weather cache, no auth,
no pinned dependencies.

Everything else is blocked by the missing raw data, unverifiable on 5 months of evaluation, or
would be optimising a formula that is about to be thrown away. The realistic conclusion is that
**model work should pause until real metered data arrives** — the `day` model already generalises
year-round, and the `week`/`month` ceilings are set by how few independent long-horizon targets
two years of data contains (18,792 and 4,392), which no architecture or hyperparameter changes.

The items with a genuine deadline are **not modelling work at all**: the Open-Meteo commercial
plan, attribution, auth, and weather caching.

## 15. ⚠️ Needs confirmation

Not determinable from the code. Please answer these:

1. **Are the 80 "shipped" users real metered data?** `data/raw/{consumer_readings,
   prosumer_readings,user_profiles}.csv` is absent, so I cannot tell whether they are measured or
   also synthetic. This decides whether *any* part of the target is real, and how §2.6 should be
   worded.
2. **License and provenance of `data/raw/`.** Source, owner, consent basis, and whether the
   derived CSV may be redistributed.
3. ~~**Open-Meteo terms compliance.**~~ **ANSWERED 2026-08-08: use is commercial.** The ERA5
   responses *are* committed inside the training CSV (53,684,640 values), no attribution exists,
   and the free Open-Meteo endpoints are non-commercial. See
   [§3.7](#37-commercial-use-and-licensing--action-required) — three actions required before
   launch. **Still open:** has the licence been reviewed by counsel?
4. **Google Maps Platform pricing tier** for the Weather API, and whether 3,780 calls per refresh
   fits your monthly allowance.
5. **Is the 170 s/page Google latency reproducible on your deployment host?** If yes it is an API
   property and Google is unusable synchronously; if no, it is this machine's network.
6. ~~**Why generate data instead of sourcing a public real dataset?**~~ **PARTLY ANSWERED
   2026-08-08: this is a demo, to be replaced by real data.** See
   [§2.6.1](#261-migrating-to-real-metered-data--what-must-change). **Still open:** when does the
   real data arrive, and will it cover the same 39 localities and two-year span?
7. **`FORECAST_NOISE = {24: 0.12, 168: 0.35}`** — where do these come from? Measured Open-Meteo
   error, v1 inheritance, or judgement?
8. **`STRIDE = 6`** — was 6 chosen by experiment, or as "windows overlap 99% so subsample"?
9. **`MIN_EPOCHS = 25`** — deliberate, given all three models hit it and the week model's best
   epoch was 1? Or inherited from v1 without revisiting?
10. **`panel_orientation` is used to compute POA and then never written to the CSV.** Deliberate
    (POA already encodes it) or an oversight? It forced `provider_parity` to recover `cos_aoi`
    algebraically from the stored POA.
11. **Intended dependency versions.** No `requirements.txt`/`pyproject.toml` exists. Should I
    generate one by pinning this environment?
12. **Is the `week` model considered production-ready?** Best epoch 1, and skill flips from
    −0.504 (validation) to +0.072 (test). I have documented it as not established.
13. **Was the target ever intended to be an hourly profile** rather than a cumulative total? The
    current framing rules out load-shape use cases entirely.
