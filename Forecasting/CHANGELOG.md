# Changelog

Dated record of changes that alter served numbers or the train/serve contract. Newest first.

---

## 2026-10-09 — One-command live forecast for fleet users

**Severity: MEDIUM — served numbers change for the CLI only; checkpoints, training data and
the HTTP API are untouched.**

`python -m src.predict --user <id> [--kind day|week|month|all]` now forecasts any of the 246
fleet users directly against live Open-Meteo weather. Removed: `--from-dataset`, `--compare`,
`--readings`, `--profile`, and the two-step `tools/export_user_feed.py` →
`--readings/--profile` flow.

**Why.** The export shifted the last 14 days of 2024 forward to "now", pairing December
readings with whatever month it was. Measured 2026-08-28 it inflated solar history ~1.46x and
the three horizons disagreed for one roof under one weather (2.02 / 3.42 / 3.56 kWh/kWp/day).

**What replaces it** (`src/user_store.py`):

| History column | Source | Checked against the dataset |
|---|---|---|
| `solar_generation_kwh` | past-14-day Open-Meteo weather → builder's PV chain × the roof's performance ratio (actual / clean physics, from its own history) | annual within 1%, daily WAPE 5.2–6.6% (4 roofs) |
| `energy_consumed_kwh` | the user's own load, same calendar weeks, shifted by whole 52-week blocks | weekday- and season-aligned by construction |
| `panel_orientation` (not in the CSV) | best match of stored POA irradiance across candidate orientations | 75/75 exact vs the builder's input profiles |

Orientation matters: the old exported `site.json` for USR_P_M014 carried the dataclass default
"South"; the roof is South-East, so live plane-of-array irradiance was computed for the wrong
azimuth.

USR_P_M014 on 2026-10-09 now gives 4.26 / 4.46 / 4.09 kWh/kWp/day (day / week / month), next
to a reconstructed history of 4.18 and the roof's October-2024 dataset yield of 3.94.

The store (`data/serving/`, ~20 MB, gitignored) is built from the training CSV on first use
(~30 s) and rebuilt whenever that file's size or mtime changes.

---

## 2026-08-28 — Pune/Nashik district rebuild, per-region calibration, fleet realism

**Severity: HIGH — retraining is mandatory, not optional.** The irradiance calibration became
per climate region, so **every checkpoint trained before this date is inconsistent with the
current serving path** and will be fed irradiance it never saw. The dataset was rebuilt and the
models must be retrained against it.

### What changed and why

**1. Pune and Nashik resolved across their districts.** Pune and Nagpur previously carried
**one coordinate each** — every user in those cities shared a single weather series, so the
model could not tell Kothrud from Baramati. `tools/locations.py` (replacing the Mumbai-only
`mumbai_locations.py`) now defines **139 localities across 27 ERA5 zones**:

| City | Localities | Zones | Coverage |
|---|---|---|---|
| Pune | 62 | 12 | PCMC (Pimpri, Chinchwad, Akurdi, Nigdi, Ravet, Bhosari, Dighi, Chikhali, Moshi, Talawade, Alandi, Chakan), Hinjewadi/Wakad IT belt, central Pune, west/east/south Pune, Maval ghats, north district, Baramati rain shadow |
| Nashik | 28 | 6 | city, Igatpuri/Trimbak ghats, Niphad–Yeola–Manmad belt, Dindori/Kalwan north, Malegaon |
| Mumbai | 37 | 6 | unchanged |
| Nagpur | 12 | 3 | resolved past its single coordinate |

**2. Irradiance calibration is now per climate region, and fitted rather than guessed.** One
Maharashtra-wide monthly vector was being applied to every city. Measured consequence: Mumbai
and Nagpur landed at 1,412 and 1,413 kWh/kWp/yr — *identical to 1 kWh* — when coastal Konkan
and inland Vidarbha genuinely differ by ~10%, and the whole monsoon ran 12–22% below published
yields inland.

`physics.REGION_IRRADIANCE_CALIBRATION` now holds five regions (konkan, ghat, desh,
rain_shadow, vidarbha), resolved from coordinates by `physics.region_for()` on **both** sides
of the pipeline. Factors were fitted by running the project's own PV chain on raw ERA5 for a
representative zone per region across 2023–2024 and solving for the monthly scale that lands a
reference array on its target yield profile (converged to <0.1% monthly error). August ranges
from **0.58 in the Ghats to 0.87 in Vidarbha** — a 50% spread the old single vector could not
express.

`apply_irradiance_calibration()` now **requires** a region or a lat/lon and raises without one,
so a caller cannot silently reintroduce the 2026-08-18 mismatch.

**3. Fleet realism.** The imperfection machinery already existed and already ran, but it had
been tuned to hit one metric — `corr(yield, GHI)` in 0.93–0.96, which it hit at 0.948 — while
the spread *between* users was never measured and had drifted to 2.7% CoV against a real
fleet's 15–25%. Consequence, measured on the trained day model: halving a user's own solar
history moved their forecast by only **5.8%**, because in training no user ever differed from
any other. The model could not personalise, and never could on that data.

Root cause: the shading term is gated by `(30 - elevation)/30`, so it adds low-sun scatter —
which moves the correlation metric — while leaving annual totals nearly untouched. Right lever
for the metric being watched, wrong lever for fleet diversity. Added `SYSTEM_QUALITY`, a flat
persistent per-user derate (roof siting, string mismatch, DC wiring, inverter vintage, cleaning
discipline) drawn once per user.

**4. Battery now dispatches.** `battery_level_kwh` was a rolling 24-hour sum of exports clipped
at capacity — it never discharged, so owning a battery changed neither imports nor exports
(measured: owners imported 0.179 kWh/h vs non-owners' 0.205 and exported *more*). It now
charges from surplus and discharges into deficit under a C-rate limit, round-trip efficiency
and a reserve floor, with grid exchange computed after the battery.

**5. Forecast-noise injection was weaker than intended.** `dataset.py` applied
`FORECAST_NOISE` by scaling the **standardised** value (`z *= 1 + e`), which is not a 12% error
on the forecast: it is 12% of `z·sigma`, shrinking to zero exactly at the feature mean where
most rows sit. For `fcst_ghi_mean_24h` a nominal 12% became roughly 5% for a typical row and 0%
for an average one. Now defined on the raw quantity and expressed in standardised space.

**6. Coverage bug found and fixed twice during the rebuild.** Dealing users round-robin over a
locality table only reaches the first N localities when N < L. Pune has 62 localities and ~38
prosumers, so the tail of the table — Lonavala, Talegaon, Vadgaon Maval, Baramati, Indapur —
received consumers only. A consumer has no panel, so the Ghat-to-rain-shadow gradient the
rebuild exists to capture was represented by **one** prosumer. Prosumers and consumers are now
dealt as separate streams spread by even stride (`(i * L) // n`) across the whole table.

### Measured before and after

| Metric | Before | After | Real |
|---|---|---|---|
| Users / rows | 180 / 3.16M | 246 / 4.32M | — |
| Fleet spread (CoV) | 2.7% | **15.6%** | 15–25% |
| Fleet spread (max/min) | 1.13x | **2.10x** | 1.8–2.5x |
| Annual yield | 1,422 | 1,353 kWh/kWp/yr | 1,350–1,450 fleet |
| Consumption within-user CoV | 10.6% | **27.1%** | 25–45% |
| Clipped hours | 0 | **671** | should be non-zero |
| Pune weather zones | 1 | **12** | — |
| Nashik | absent | **28 localities / 6 zones** | — |
| corr(yield, GHI) pooled | 0.995 | 0.878 | — |
| corr(yield, GHI) within-user | — | **0.922** | 0.93–0.96 |

Per-region yield now separates properly: ghat 1,150 / konkan 1,276 / vidarbha 1,442 /
desh 1,425 / rain_shadow 1,563 kWh/kWp/yr. Within Pune district alone, Lonavala lands at 873
and Nigdi at 1,590.

**Requested placement:** `USR_P_001` is pinned to **Model Colony, Pune (411016)** at
18.5286, 73.8385 — 18°31'42.8"N 73°50'18.5"E — with a **2 kW** array. `USR_P_002` deliberately
stays a 5 kW Pune roof so earlier forecast checks remain comparable.

### Known gaps after this change

* **`CLOUD_ATTENUATION_A/B` are stale.** They were fitted against the *old* single-vector
  calibrated CSV, so the Google provider's reconstructed irradiance now targets the wrong scale.
  Re-run `tools/fit_cloud_attenuation.py` before trusting `--weather-source google`.
  Open-Meteo is unaffected.
* **Daily p5 floor is 1.43 kWh/kWp/day** against an estimated real 0.6–1.2. The tail is deeper
  than it was per region (ghat 0.90, konkan 1.28) but the fleet-wide floor is still optimistic,
  which matters most for the trading engine's "quantity that can safely be traded". The
  benchmark band is an estimate, not a cited source; pin it before tuning further.
* **Held-out loss will rise** against the pre-rebuild numbers. That is correct — irreducible
  variance was restored. Judge on live delivery accuracy, not on held-out loss.
* `is_holiday` remains unfixed for years after 2024 (movable festivals).

---

## 2026-08-18 — Irradiance calibration was applied at training but not at serving

**Severity: HIGH.** Every live forecast since the serving path was written fed the production
head irradiance up to **1.8× brighter** than anything it saw in training, worst in the monsoon.
Consumption was effectively unaffected.

### What it was

`tools/build_training_dataset.py` has always scaled GHI, DNI and DHI by
`MONTHLY_IRRADIANCE_CALIBRATION` before writing the training CSV — August factor **0.55** —
because raw ERA5 runs roughly 50–90% too sunny through the Indian monsoon. That calibration is
why the dataset lands at 1,422 kWh/kWp/yr, inside the real Maharashtra band of 1,400–1,600.

**`src/weather.py` never applied it.** The constant was defined only inside the builder, so the
live Open-Meteo provider returned raw irradiance straight from the API. The models were trained
on calibrated values and served uncalibrated ones.

### How it was found

Not by a failing metric — every metric in `artifacts/reports/` looked fine, because evaluation
reads the calibrated CSV and never touches `weather.py`. It surfaced from a sensitivity test
asking whether live weather influenced the output at all.

Day-horizon production elasticity, measured at an August anchor for `USR_P_002`:

| Perturbed input | ×0.6 | ×1.4 |
|---|---|---|
| Forward forecast (GHI + clearness) | −17.0% | +15.0% |
| Window irradiance (GHI/DNI/DHI/POA) | −7.6% | +7.4% |
| Solar meter history | −3.3% | +4.5% |

Irradiance dominates the production head — about 4× the influence of the meter history. That
made the input scale worth checking, and the scale was wrong.

### Evidence

Isolated with same coordinate, same month, same year, same provider, so no confounders:

```
RAW ERA5 archive, Pune, Aug 2024 (uncalibrated)   387.4 W/m²  daylight mean GHI
Training CSV, same coordinate and month           215.8 W/m²
ratio                                               1.80×      (1 / 0.55 = 1.82×, as predicted)
```

Live Open-Meteo for the same coordinate in August measured 468–472 W/m², against a training
range of 215.8–267.2 W/m² for that month.

Implied live-vs-training ratio by month: Jun 1.45×, Jul 1.41×, **Aug 1.82×**, Sep 1.28×,
Oct 1.10×, Nov 1.09×, Dec 1.02×, Jan 1.05×, Feb 1.04×, Mar 0.96×, **Apr 0.91×** (slightly
*under*-read), May 0.96×.

### Why no guard caught it

`clamp_to_training_range` exists for exactly this failure class, but `WEATHER_TRAINING_RANGE`
covered only the 14 `WEATHER_API` fields. **`solar_irradiance_w_m2`, `dni_w_m2` and `dhi_w_m2`
were not in it** — the guard had a hole precisely where the most influential features live.
`uv_index` *was* covered and is derived from GHI, but even at raw August irradiance it stayed
inside its own bounds, so nothing warned.

### What changed

| File | Change |
|---|---|
| `src/physics.py` | **New home** for `MONTHLY_IRRADIANCE_CALIBRATION`, plus `apply_irradiance_calibration()` and the `IRRADIANCE_COLUMNS_RAW` / `_FEATURE` name tuples. Placed here for the same reason the module exists: both the builder and the serving path import it, so they cannot drift again. |
| `src/weather.py` | `OpenMeteoProvider` now takes `calibrate: bool = True` and applies the factors immediately after the numeric coercion — **before** `derive_api_columns`, so `uv_index` is derived from calibrated GHI exactly as it was at training. |
| `src/config.py` | Added the three irradiance columns to `WEATHER_TRAINING_RANGE`, measured across all 3,157,920 training rows: GHI (0.0, 1122.0), DNI (0.0, 976.4), DHI (0.0, 495.0). |
| `tools/build_training_dataset.py` | Now imports the constant from `physics` and calls the shared function. Re-exported under its old name for backwards compatibility. Output verified **bit-identical**. |

**`GoogleWeatherProvider` is deliberately exempt.** Its GHI is reconstructed by
`physics.ghi_from_cloud_cover`, whose `CLOUD_ATTENUATION_A/B` were fitted by
`tools/fit_cloud_attenuation.py` against `solar_irradiance_w_m2` read out of the training CSV —
values that were *already* calibrated. The reconstruction therefore targets the calibrated scale
by construction, and calibrating again would correct twice. `HybridProvider` is consistent as a
result: its past hours come from the now-calibrated Open-Meteo, its forward hours from
already-calibrated-scale Google. **If the calibration factors ever change, refit the attenuation
coefficients.**

### Measured effect

`USR_P_002` (Pune prosumer, 5 kW), live Open-Meteo, same feed, calibration off vs on:

| | daylight mean GHI served |
|---|---|
| Before | 472.2 W/m² |
| After | **261.6 W/m²** |
| Training CSV, Pune August | 215.8 – 267.2 W/m² |

| Horizon | cons before | cons after | prod before | prod after | change |
|---|---|---|---|---|---|
| day | 6.46 | 6.34 | 21.24 | **15.47** | **−27.1%** |
| week | 47.22 | 44.63 | 144.24 | **104.52** | **−27.5%** |
| month | 196.78 | 194.20 | 451.31 | 468.54 | +3.8% |

Consumption moves ≤5%, as expected — weather is a weak driver of household load.

### What this does and does not fix

Approximate decomposition of the day-production excess for the test case above, against a
physically plausible ~11.5 kWh for a 5 kW Pune roof in August:

| Cause | share | fixed? |
|---|---|---|
| Irradiance calibration mismatch | ~60% | **yes** |
| Feed timestamp shift (December history vs August weather) | ~30% | no — an artifact of `export_user_feed.py`, absent with a real feed |
| Model's own monsoon bias | ~10% | no — see README §14.4, it is a data-volume problem |

The month head is **not** improved (+3.8%); it was already close, because past ~day 10 it rests
on clear-sky climatology rather than forecast irradiance.

### Caveat, and the follow-up worth doing

The factors were fitted against ERA5 **reanalysis**, but the live endpoint serves ICON/GFS/IFS
**forecast** models, which may not share the same monsoon bias. Applying the reanalysis
calibration to forecast output is therefore an assumption — a well-evidenced one (it lands live
GHI inside the training band) but not a measurement.

The rigorous version is to fit serving-side factors directly, the way
`tools/fit_cloud_attenuation.py` fits the cloud→GHI curve: log Open-Meteo forecast GHI against
subsequent archive GHI for the same hours over a monsoon, and fit per-month. Until then, treat
`calibrate=False` as the switch to reproduce pre-fix behaviour.

### Not affected

- **Training, evaluation and `--from-dataset`.** All read the calibrated CSV directly and never
  touch `weather.py`. Every number in `artifacts/reports/` is unchanged.
- **Checkpoints and preprocessors.** No retraining required; this is a serving-side input fix.
- **`src/provider_parity.py`.** It rebuilds features from the training frame's own cloud cover
  using the same attenuation curve, so it stays on the calibrated scale and is self-consistent.

---

## 2026-08-18 — Full train/serve parity audit (follow-up to the calibration fix)

Triggered by the obvious question after the fix above: if one transform was applied on one side
of the pipeline and not the other, are there more? Every place the builder and the serving path
produce the same feature was checked. **No further derivation drift was found.** Four items
remain open; none is a silent scale error of the calibration kind.

### Verified clean

| Check | Method | Result |
|---|---|---|
| **Feature derivation parity** | Ran identical weather through the builder's derivation sequence and `live_features.build_window_frame`, diffed every feature on a 168 h window | **All 72 numeric features identical** to floating-point tolerance |
| **Calendar flags** | `calendar_features.add_calendar_columns` vs the training CSV's own columns, 17,544 h | `is_weekend` **100%**, `is_holiday` **100%**, `is_peak_hours` **100%** — the rules recovered by inspection are exactly right |
| **`day_length_h`** | Recomputed from stored elevation | 100% self-consistent. The frame's first/last dates are partial, but they fall outside every window by construction (frame starts `window + 168` h before the anchor and ends 168 h after it) |
| **Archive vs forecast endpoint** | Same coordinate, 1,248 overlapping hours, all 13 numeric variables | GHI ratio **1.000** (MAE 1.4 W/m² on a mean of 397); every variable within 1%. Open-Meteo backfills the forecast endpoint's past hours with the same reanalysis, so the ERA5-fitted calibration **is** correct for the window's past hours |

That last result resolves half the caveat recorded in the entry above.

### Still open

**1. Forward forecast hours are unvalidated — the largest remaining unknown.**
The archive-vs-forecast comparison covered *past* hours, which are reanalysis backfill. The
genuinely forward hours are model output (ICON/GFS/IFS) and could carry a different monsoon bias.
Those hours drive `fcst_ghi_mean_*` and `fcst_clearness_mean_*`, measured as the **strongest**
single input to the production head (−17% / +15% at ×0.6 / ×1.4). To measure: log forecast GHI at
issue time, compare against archive GHI for the same hours a week later, fit per-month.

**2. `GoogleWeatherProvider` reports sea-level pressure where training used surface pressure.**
`_flatten_google_hour` reads `airPressure.meanSeaLevelMillibars`; the training data used ERA5
`surface_pressure`. Measured at Pune (560 m): **surface 944.65 hPa vs an MSL figure near 1010** —
a ~66 hPa error. It sits *inside* `WEATHER_TRAINING_RANGE` (936.1–1018.3), so nothing clamps and
nothing warns. Mumbai is at sea level and unaffected; **Pune and Nagpur are not**. Fix is the
barometric conversion `P_sfc = P_msl · (1 − 0.0065·h/288.15)^5.255`, which needs an elevation
source — Open-Meteo returns one in its payload. Google-path only, and Google is not the default.

**3. `is_holiday` is wrong for any year past 2024.**
`OBSERVED_HOLIDAYS` ends at 2024, so later years fall back to 5 fixed dates and miss roughly 24 of
29 — movable festivals cannot be computed from a rule. It warns loudly on every live run. One
binary feature for 24 h, so it nudges rather than breaks, but festival-week consumption figures
should not be quoted until `ENERGY_HOLIDAY_FILE` is supplied from an authoritative calendar.

**4. The range guard would not have caught the calibration bug on its own.**
Worth stating plainly, because it tempers the value of the `WEATHER_TRAINING_RANGE` addition:
raw uncalibrated August GHI never exceeded the training maximum of 1,122 W/m² (that maximum comes
from clear April days, while raw August peaks sit below it). **A 1.8× systematic scale error hid
entirely inside a min/max range.** Bounds catch outliers, not distribution shifts. The real
protection against a recurrence is the shared constant in `physics.py`, not the guard.

---

## Earlier

Changes before this file existed are recorded in README.md §14.4 ("Known issues, and why each
one is currently hard to fix"), including the `MIN_EPOCHS` 25→1 reduction, the rejected `week`
tuning sweep, and the adoption of the per-head production specialist — all dated 2026-08-09.
