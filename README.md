# Member 4 â€” Synthetic Sound Generation & FFT Analysis

Smart Beehive Digital Twin Â· `twin_backend/analysis/sound/`

> **Synthetic / Simulated Audio (Not Real Microphone Data)**
>
> Every signal, feature, plot and JSON file in this module comes from audio
> **generated mathematically with NumPy**. The INMP441 microphone is **not**
> simulated in Wokwi, so no real INMP441 reading and no real beehive recording
> is used anywhere here.

---

## 1. Module purpose

Member 4 owns the "sound" part of the digital twin:

1. **Generate** synthetic bee-like buzz signals for three demo scenarios
   (`normal`, `abnormal`, `simulated_swarming`).
2. **Analyse** each signal with an FFT and extract three features:
   dominant frequency, spectral energy and a synthetic dB-like sound level.
3. **Classify** the signal as `NORMAL` or `ABNORMAL` using experimental thresholds.
4. **Package** the results for the rest of the team:
   - a canonical 7-field JSON payload (Member 3 â†’ MQTT, Member 8 â†’ storage/reports),
   - an analysis *finding* (Member 6 â†’ health index & swarming),
   - lightweight plot data (Member 7 â†’ Plotly dashboard).
5. **Visualise** the signals (PNG plots) and provide a demo and unit tests.

| File | What it contains |
|---|---|
| `audio_generator.py` | `generate_audio()` and the scenario signal parameters |
| `fft_analysis.py` | `extract_sound_features()`, thresholds, `build_sound_features_payload()`, `build_sound_finding()`, `analyze_scenario()` |
| `sound_plots.py` | `plot_scenario_waveform_and_fft()`, `plot_scenarios_comparison()` (Matplotlib, `Agg` backend) |
| `demo_sound.py` | Runs the three scenarios, writes JSON + PNG outputs, prints a summary |
| `samples/` | Generated JSON payloads and `plots/` PNG files |
| `../../../tests/test_sound_analysis.py` | Pytest unit tests |

## 2. Dependencies

| Package | Used for |
|---|---|
| **NumPy** | Signal generation, random noise (`default_rng`), array math |
| **SciPy** | `scipy.fft.rfft`, `scipy.fft.rfftfreq`, `scipy.signal.windows.hann` |
| **Matplotlib** | PNG visualisations (non-interactive `Agg` backend) |
| **Pytest** | Unit tests |

Everything else is the Python standard library (`json`, `math`, `datetime`, `pathlib`).
No ML libraries, no audio-hardware libraries, no MQTT libraries.

## 3. Installation and setup

From the project root (the folder that contains `twin_backend/` and `requirements.txt`):

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or newer is recommended (developed and tested with Python 3.13).

## 4. Running the demo

```bash
python -m twin_backend.analysis.sound.demo_sound
```

The demo uses a fixed seed (`seed=42`) and, for each scenario, calls
`analyze_scenario()`, saves the canonical payload and draws the plots.

Generated outputs:

| File | Content |
|---|---|
| `samples/normal.json` | Canonical 7-field payload, `normal` scenario |
| `samples/abnormal.json` | Canonical 7-field payload, `abnormal` scenario |
| `samples/simulated_swarming.json` | Canonical 7-field payload, `simulated_swarming` scenario |
| `samples/plots/normal_waveform_fft.png` | Waveform (first 50 ms) + FFT spectrum (0â€“1000 Hz) |
| `samples/plots/abnormal_waveform_fft.png` | Same, abnormal scenario |
| `samples/plots/simulated_swarming_waveform_fft.png` | Same, simulated swarming scenario |
| `samples/plots/scenarios_comparison.png` | 3 rows (one per scenario) Ã— waveform/spectrum, shared axes |

Every plot shows the disclaimer **"Synthetic / Simulated Audio (Not Real Microphone Data)"**
in its title. The `timestampUtc` in the JSON files is the time the demo was run;
the feature values are reproducible because the seed is fixed.

Actual output of the demo run (seed 42):

```text
Scenario             | Dominant Freq (Hz) | Spectral Energy | Synthetic Sound Level | Sound Status
--------------------------------------------------------------------------------------------------
normal               |             220.00 |        0.014790 |                 61.70 | NORMAL
abnormal             |             360.00 |        0.072361 |                 68.64 | ABNORMAL
simulated_swarming   |             480.00 |        0.165113 |                 72.19 | ABNORMAL
```

## 5. Running the tests

```bash
pytest -v tests/test_sound_analysis.py
```

The tests are deterministic (fixed seeds), take a few seconds, and need no
microphone, Wokwi, MQTT broker or network. Plot tests write into pytest's `tmp_path`.

## 6. Signal generation (`audio_generator.py`)

```python
generate_audio(scenario, duration_seconds=2.0, sample_rate=4000, seed=None) -> dict
```

### Key terms

| Term | Default | Meaning |
|---|---:|---|
| Sample rate `fs` | 4000 Hz | How many samples are taken per second |
| Duration `T` | 2.0 s | Length of the signal |
| Number of samples `N` | `round(T Â· fs)` = 8000 | Length of the array |
| Nyquist frequency | `fs / 2` = 2000 Hz | Highest frequency that can be represented without aliasing |

Minimum allowed sample rate: **1000 Hz** (Nyquist 500 Hz). Any component whose
frequency is â‰¥ the Nyquist frequency is **skipped** (e.g. at 1000 Hz the 540, 720 and
960 Hz components are dropped), while the primary frequencies 220/360/480 Hz always
stay below 500 Hz and remain distinguishable.

### The formula

```
signal(t) = (1 + m Â· sin(2Ï€Â·f_amÂ·t + Ï†_am)) Â· Î£_i A_i Â· sin(2Ï€Â·f_iÂ·t + Ï†_i)  +  noise(t)
```

- **Sine-wave components** `A_i Â· sin(2Ï€ f_i t + Ï†_i)`: the "tones" of the buzz.
  The first component is the intended dominant frequency; the others are
  secondary components/harmonics.
- **Amplitude modulation (AM)** `1 + m Â· sin(2Ï€ f_am t)`: the loudness slowly swells
  and fades, like an agitated buzz. Depth `m` = how strong, rate `f_am` = how fast.
- **Gaussian noise** `noise(t) ~ Normal(0, Ïƒ)`: random background hiss.
- **Random phases** `Ï†_i`, `Ï†_am` are drawn from the same random generator.

### Scenario parameters (experimental design choices, not biological measurements)

| Scenario | Components (Hz : amplitude) | Noise Ïƒ | AM depth | AM rate |
|---|---|---:|---:|---:|
| `normal` | **220 : 0.15**, 110 : 0.06, 440 : 0.05 | 0.02 | 0.10 | 4 Hz |
| `abnormal` | **360 : 0.30**, 180 : 0.12, 720 : 0.15, 540 : 0.08 | 0.06 | 0.30 | 7 Hz |
| `simulated_swarming` | **480 : 0.45**, 960 : 0.25, 240 : 0.12, 720 : 0.10 | 0.08 | 0.45 | 11 Hz |

So: *normal* is low, stable and quiet; *abnormal* is higher-pitched, louder and
noisier; *simulated swarming* is the highest-pitched, loudest and most modulated.

### Reproducibility

Randomness comes from `numpy.random.default_rng(seed)`. The same `seed` always gives
exactly the same signal; `seed=None` gives a different signal each call.

### Return value

```python
{
    "signal": np.ndarray,        # 1-D, float64, length N, all finite
    "timeAxis": np.ndarray,      # seconds, t_n = n / fs, same length
    "sampleRate": int,
    "durationSeconds": float,
    "scenario": str,
    "isSynthetic": True,
    "note": "Synthetic audio generated mathematically via NumPy; not a real microphone or INMP441 recording."
}
```

`ValueError` is raised for an unknown scenario, `duration_seconds <= 0`,
`sample_rate < 1000`, or a duration/sample-rate combination that gives 0 samples.

## 7. FFT and feature extraction (`fft_analysis.py`)

```python
extract_sound_features(signal, sample_rate) -> dict
```

### Pipeline, step by step

1. **Validate & convert** â€” the input must be a non-empty, 1-D, real numeric array
   without NaN/Inf, and `sample_rate > 0`; it is converted to `float64`.
2. **Remove the DC offset** â€” `x_c = x âˆ’ mean(x)`. A constant offset is not sound;
   removing it stops the 0 Hz bin from dominating.
3. **Hann window** â€” `y = x_c Â· h`, with `h = scipy.signal.windows.hann(N, sym=False)`
   (periodic Hann). The FFT assumes the signal repeats forever; cutting it at
   arbitrary points creates fake frequencies ("spectral leakage"). The Hann window
   fades the ends to zero and greatly reduces this leakage.
   For very short signals (`N < 8`) a rectangular window (all ones) is used instead.
4. **Real FFT** â€” `X = scipy.fft.rfft(y)`. For real signals only the non-negative
   frequencies are needed, which is what `rfft` returns (`N//2 + 1` bins).
5. **Frequency bins** â€” `f_k = scipy.fft.rfftfreq(N, 1/fs)`, i.e. `f_k = k Â· fs / N`.
   Resolution with the defaults: 4000 / 8000 = **0.5 Hz** per bin; the last bin is
   at most the Nyquist frequency.
6. **Single-sided amplitude spectrum** â€”
   `|A_k| = c_k Â· |X_k| / (N Â· CG)`, where `CG = mean(h)` is the window's coherent gain
   (0.5 for Hann) and `c_k = 1` for DC (and the Nyquist bin when `N` is even), `2`
   otherwise. With this normalisation a sine of amplitude 0.15 shows a peak of â‰ˆ 0.15.

### Feature 1 â€” `dominantFrequencyHz`

The frequency `f_k` of the largest `|A_k|` with `k â‰¥ 1` (the DC bin is excluded),
rounded to 2 decimals. If there is no meaningful peak (signal of 1 sample, or the
peak is â‰¤ 1e-12, e.g. silence), the result is `0.0`.

### Feature 2 â€” `spectralEnergy`

$$
E = \frac{\sum_k w_k\,|X_k|^2}{N\,\sum_n h_n^2}
$$

- `X_k`: rfft of the DC-removed, windowed signal; `h_n`: the window; `N`: number of samples.
- `w_k`: one-sided correction â€” `1` for DC, `1` for the Nyquist bin (only exists when
  `N` is even), `2` for every other bin (each positive bin also stands for its
  negative-frequency twin). This handles odd and even `N` correctly.

By **Parseval's theorem**, `Î£_k w_k |X_k|Â² = N Â· Î£_n (x_c,n Â· h_n)Â²`, so

$$
E = \frac{\sum_n (x_{c,n} h_n)^2}{\sum_n h_n^2}
$$

which is the window-weighted **mean power** of the signal. For a sine of amplitude
`A`, `E â‰ˆ AÂ²/2` (a 0.5-amplitude sine gives â‰ˆ 0.125; this is checked in the tests).
The value is never negative and is rounded to 6 decimals.

### Feature 3 â€” `soundLevel` (synthetic dB-like level)

$$
RMS = \sqrt{\frac{1}{N}\sum_{n=1}^{N} x_{c,n}^2}
$$

(`x_c` is the DC-removed signal.)

$$
soundLevel = \mathrm{clip}\left(60 + 20\log_{10}\left(\frac{\max(RMS,\ 10^{-12})}{0.1}\right),\ 0,\ 120\right)
$$

An RMS of 0.1 maps to 60; doubling the RMS adds â‰ˆ 6. Rounded to 2 decimals.
**This is a synthetic demo scale, not a calibrated sound-pressure level in dB SPL.**

### Return value

```python
{
    "dominantFrequencyHz": float,
    "spectralEnergy": float,
    "soundLevel": float,
    "soundStatus": "NORMAL" | "ABNORMAL",
    "isSynthetic": True,
    "thresholdsUsed": {
        "normalFreqMinHz": 180.0, "normalFreqMaxHz": 280.0,
        "maxNormalSpectralEnergy": 0.04, "maxNormalSoundLevel": 67.0
    },
    "plotData": {"timeAxis": [...], "waveform": [...],
                 "frequenciesHz": [...], "magnitudes": [...]}
}
```

## 8. Classification

Module-level constants in `fft_analysis.py` (read at call time, so they can be changed):

```python
NORMAL_FREQ_MIN_HZ = 180.0
NORMAL_FREQ_MAX_HZ = 280.0
MAX_NORMAL_SPECTRAL_ENERGY = 0.04
MAX_NORMAL_SOUND_LEVEL = 67.0
```

**Rule:** the signal is `ABNORMAL` if **any** of these is true, otherwise `NORMAL`:

- `dominantFrequencyHz` is outside `[180, 280]` Hz,
- `spectralEnergy > 0.04`,
- `soundLevel > 67.0`.

Results for the default settings with seed 42 (all three rules agree for each scenario):

| Scenario | Dominant (Hz) | Energy | Level | Status |
|---|---:|---:|---:|---|
| `normal` | 220.00 | 0.014790 | 61.70 | `NORMAL` |
| `abnormal` | 360.00 | 0.072361 | 68.64 | `ABNORMAL` |
| `simulated_swarming` | 480.00 | 0.165113 | 72.19 | `ABNORMAL` |

The same classifications were also checked with other seeds and with sample rates
of 1000 Hz and 8000 Hz.

> **These are experimental demo thresholds, not biologically validated beehive-health standards.**

## 9. Canonical JSON examples (synthetic)

Topic intended for later MQTT integration: `beehive/hive-01/sound/features`.
The payload has **exactly seven fields** â€” nothing more. These values are copied
from the `samples/*.json` files written by the demo (seed 42). They describe
**synthetic** audio, not measurements.

`normal`:

```json
{
  "deviceId": "hive-01",
  "timestampUtc": "2026-12-12T09:34:32Z",
  "scenario": "normal",
  "dominantFrequencyHz": 220.0,
  "spectralEnergy": 0.01479,
  "soundLevel": 61.7,
  "soundStatus": "NORMAL"
}
```

`abnormal`:

```json
{
  "deviceId": "hive-01",
  "timestampUtc": "2026-12-12T09:34:32Z",
  "scenario": "abnormal",
  "dominantFrequencyHz": 360.0,
  "spectralEnergy": 0.072361,
  "soundLevel": 68.64,
  "soundStatus": "ABNORMAL"
}
```

`simulated_swarming`:

```json
{
  "deviceId": "hive-01",
  "timestampUtc": "2026-12-12T09:34:33Z",
  "scenario": "simulated_swarming",
  "dominantFrequencyHz": 480.0,
  "spectralEnergy": 0.165113,
  "soundLevel": 72.19,
  "soundStatus": "ABNORMAL"
}
```

## 10. Team integration guide

Quick start for any member:

```python
from twin_backend.analysis.sound import analyze_scenario

result = analyze_scenario("simulated_swarming", seed=42)
result["payload"]   # canonical 7-field dict  (Members 3 and 8)
result["finding"]   # health finding          (Member 6)
result["features"]["plotData"]  # chart data  (Member 7)
```

### Member 3 â€” Backend / MQTT bridge

- Use `build_sound_features_payload(features, scenario, device_id="hive-01", timestamp_utc=None)`.
- It returns exactly: `deviceId`, `timestampUtc` (ISO 8601 UTC ending in `Z`),
  `scenario`, `dominantFrequencyHz`, `spectralEnergy`, `soundLevel`, `soundStatus`.
  All numbers are native Python floats, so `json.dumps(payload)` works directly.
- Intended topic: `beehive/hive-01/sound/features`.
- Member 4's module does **not** publish to MQTT; the bridge is Member 3's job.

### Member 6 â€” Health index & swarming

- Use `build_sound_finding(features, scenario, timestamp_utc=None)`:

```python
{
    "status": "NORMAL" | "WARNING",
    "riskFactors": [] | ["ABNORMAL_SOUND"],
    "message": "Synthetic sound analysis indicates ...",
    "observedValue": <dominantFrequencyHz>,
    "threshold": <NORMAL_FREQ_MAX_HZ, 280.0>,
    "timestampUtc": "YYYY-MM-DDTHH:MM:SSZ"
}
```

- `soundStatus == "NORMAL"` â†’ `status = "NORMAL"`, no risk factors.
- `soundStatus == "ABNORMAL"` â†’ `status = "WARNING"`, `riskFactors = ["ABNORMAL_SOUND"]`;
  the message lists which thresholds were exceeded.
- The finding comes from **experimental analysis of synthetic audio**; it is a demo
  input to the health index, not a biological diagnosis.

### Member 7 â€” Dashboard / Plotly

`features["plotData"]` contains four lists of native floats (JSON-ready):

| Key | Content | Use |
|---|---|---|
| `timeAxis` | seconds, first 0.05 s (â‰¤ 1000 points) | x-axis of a waveform line chart |
| `waveform` | signal samples, same length as `timeAxis` | y-axis of the waveform chart |
| `frequenciesHz` | 0 â€¦ min(1000 Hz, Nyquist) (â‰¤ 2048 points) | x-axis of a spectrum chart |
| `magnitudes` | single-sided amplitude spectrum, same length | y-axis of the spectrum chart |

Example: `go.Scatter(x=plotData["frequenciesHz"], y=plotData["magnitudes"])`, plus a
vertical line at `dominantFrequencyHz`. Please label the charts as synthetic audio.

### Member 8 â€” Reports / Database

- Store the canonical payload as-is (one row/document per payload); the seven field
  names and types are stable. `samples/*.json` are ready-made examples.
- `soundStatus`, `dominantFrequencyHz`, `spectralEnergy` and `soundLevel` can be used
  in report tables; the PNG plots in `samples/plots/` can be embedded in reports.
- Reports should state that the sound data is synthetic.

## 11. Limitations

- Signals are **mathematically generated** (sines + noise + modulation).
- They are **not** actual beehive recordings and **not** INMP441 microphone data.
- **No biological diagnosis** is performed.
- Thresholds and scenario parameters are **experimental** demo values.
- Results do **not** establish real colony health or real swarming behaviour.
- The synthetic sound level is not calibrated dB SPL.
- Real hardware microphone (INMP441) integration is a **future task**.
