# Changelog

Dated record of changes that alter served numbers or the train/serve contract. Newest first.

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
