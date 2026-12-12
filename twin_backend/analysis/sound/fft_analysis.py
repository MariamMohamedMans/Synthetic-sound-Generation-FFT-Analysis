"""FFT-based feature extraction and classification for synthetic audio (Member 4).

All features computed here come from SYNTHETIC audio produced by
``audio_generator.generate_audio``. They are not real microphone or INMP441
measurements, and the classification thresholds are experimental demo values,
not biologically validated beehive-health standards.

Processing pipeline used by ``extract_sound_features``:

1. Convert the input to a 1-D ``np.float64`` array and validate it.
2. Remove the DC offset:            x_c = x - mean(x)
3. Apply a periodic Hann window h:  y = x_c * h
   (rectangular window fallback for signals shorter than 8 samples)
4. Real FFT:                        X = scipy.fft.rfft(y)
5. Frequency bins:                  f_k = scipy.fft.rfftfreq(N, 1 / fs)
6. Single-sided amplitude spectrum: |A_k| = c_k * |X_k| / (N * CG)
   with CG = mean(h) (window coherent gain) and c_k = 1 for DC/Nyquist, else 2
7. Dominant frequency = f_k of the largest |A_k| with k >= 1 (DC excluded).
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from numbers import Real

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal.windows import hann

from .audio_generator import ALLOWED_SCENARIOS, generate_audio

# ---------------------------------------------------------------------------
# Experimental classification thresholds (configurable demo values).
# These are NOT biologically validated beehive-health standards.
# ---------------------------------------------------------------------------
NORMAL_FREQ_MIN_HZ = 180.0
NORMAL_FREQ_MAX_HZ = 280.0
MAX_NORMAL_SPECTRAL_ENERGY = 0.04
MAX_NORMAL_SOUND_LEVEL = 67.0

# Synthetic dB-like level: 60 + 20*log10(RMS / REFERENCE_RMS), clipped.
REFERENCE_RMS = 0.1
REFERENCE_LEVEL_DB = 60.0
MIN_SOUND_LEVEL = 0.0
MAX_SOUND_LEVEL = 120.0
RMS_EPSILON = 1e-12

# Signals shorter than this use a rectangular window instead of Hann.
MIN_SAMPLES_FOR_HANN = 8
# Peaks below this amplitude are treated as "no meaningful peak".
MIN_PEAK_MAGNITUDE = 1e-12

# Lightweight plot-data settings (for the dashboard / JSON).
PLOT_WAVEFORM_SECONDS = 0.05
PLOT_MAX_WAVEFORM_POINTS = 1000
PLOT_MAX_FREQUENCY_HZ = 1000.0
PLOT_MAX_SPECTRUM_POINTS = 2048

SOUND_STATUS_NORMAL = "NORMAL"
SOUND_STATUS_ABNORMAL = "ABNORMAL"
ALLOWED_SOUND_STATUSES = (SOUND_STATUS_NORMAL, SOUND_STATUS_ABNORMAL)

CANONICAL_PAYLOAD_FIELDS = (
    "deviceId",
    "timestampUtc",
    "scenario",
    "dominantFrequencyHz",
    "spectralEnergy",
    "soundLevel",
    "soundStatus",
)


# ---------------------------------------------------------------------------
# Input validation helpers
# ---------------------------------------------------------------------------
def _validate_signal(signal: np.ndarray) -> np.ndarray:
    """Return the signal as a validated 1-D float64 array."""
    try:
        array = np.asarray(signal)
    except (ValueError, TypeError) as error:
        raise ValueError(f"signal must be a real numeric array: {error}") from error

    if array.dtype.kind not in "iuf":
        raise ValueError(
            f"signal must contain real numeric values, got dtype {array.dtype}."
        )
    if array.ndim != 1:
        raise ValueError(f"signal must be one-dimensional, got {array.ndim} dimensions.")
    if array.size == 0:
        raise ValueError("signal must not be empty.")

    array = array.astype(np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError("signal must not contain NaN or Inf values.")
    return array


def _validate_sample_rate(sample_rate: int) -> float:
    """Return the sample rate as a positive finite float."""
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, Real):
        raise ValueError("sample_rate must be a positive number in Hz.")
    rate = float(sample_rate)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate!r}.")
    return rate


def _validate_scenario(scenario: str) -> str:
    if scenario not in ALLOWED_SCENARIOS:
        raise ValueError(
            f"Invalid scenario {scenario!r}. "
            f"Allowed scenarios are: {', '.join(ALLOWED_SCENARIOS)}."
        )
    return scenario


# ---------------------------------------------------------------------------
# Spectrum and feature helpers
# ---------------------------------------------------------------------------
def _analysis_window(n_samples: int) -> np.ndarray:
    """Periodic Hann window, or a rectangular window for very short signals."""
    if n_samples < MIN_SAMPLES_FOR_HANN:
        return np.ones(n_samples, dtype=np.float64)
    return hann(n_samples, sym=False).astype(np.float64)


def _one_sided_weights(n_samples: int, n_bins: int) -> np.ndarray:
    """Weights w_k: 1 for DC (and Nyquist when N is even), 2 for other bins."""
    weights = np.full(n_bins, 2.0)
    weights[0] = 1.0
    if n_samples % 2 == 0 and n_bins > 1:
        weights[-1] = 1.0  # the last rfft bin is the Nyquist bin only for even N
    return weights


def _compute_spectrum(signal: np.ndarray, sample_rate: float) -> dict:
    """Run steps 2-6 of the pipeline and return the spectrum pieces."""
    n_samples = signal.size
    centered = signal - np.mean(signal)
    window = _analysis_window(n_samples)

    spectrum = rfft(centered * window)
    frequencies = rfftfreq(n_samples, d=1.0 / sample_rate)
    weights = _one_sided_weights(n_samples, spectrum.size)

    # Amplitude normalised by N and the window coherent gain, so a sine of
    # amplitude A shows a peak of about A.
    coherent_gain = float(np.mean(window))
    magnitudes = weights * np.abs(spectrum) / (n_samples * coherent_gain)

    return {
        "centered": centered,
        "window": window,
        "spectrum": spectrum,
        "frequencies": frequencies,
        "weights": weights,
        "magnitudes": magnitudes,
    }


def _dominant_frequency(frequencies: np.ndarray, magnitudes: np.ndarray) -> float:
    """Frequency of the largest non-DC peak, or 0.0 if there is none."""
    if magnitudes.size < 2:
        return 0.0
    peak_index = 1 + int(np.argmax(magnitudes[1:]))  # skip the DC bin (k = 0)
    if magnitudes[peak_index] <= MIN_PEAK_MAGNITUDE:
        return 0.0
    return round(float(frequencies[peak_index]), 2)


def _spectral_energy(spectrum: np.ndarray, weights: np.ndarray, window: np.ndarray) -> float:
    """Parseval-consistent normalised energy.

    E = sum_k(w_k * |X_k|^2) / (N * sum_n(h_n^2))

    By Parseval's theorem this equals the window-weighted mean power of the
    DC-removed signal, so for a sine of amplitude A it is about A^2 / 2.
    """
    n_samples = window.size
    window_power = float(np.sum(window**2))
    if window_power <= 0.0:
        return 0.0
    energy = float(np.sum(weights * np.abs(spectrum) ** 2)) / (n_samples * window_power)
    return round(max(energy, 0.0), 6)


def _sound_level(centered: np.ndarray) -> float:
    """Synthetic dB-like level (NOT calibrated dB SPL).

    RMS = sqrt(mean(x_c^2))
    level = clip(60 + 20*log10(max(RMS, eps) / 0.1), 0, 120)
    """
    rms = float(np.sqrt(np.mean(centered**2)))
    level = REFERENCE_LEVEL_DB + 20.0 * math.log10(max(rms, RMS_EPSILON) / REFERENCE_RMS)
    level = min(max(level, MIN_SOUND_LEVEL), MAX_SOUND_LEVEL)
    return round(level, 2)


def _current_thresholds() -> dict:
    """Thresholds read at call time so the module constants stay configurable."""
    return {
        "normalFreqMinHz": float(NORMAL_FREQ_MIN_HZ),
        "normalFreqMaxHz": float(NORMAL_FREQ_MAX_HZ),
        "maxNormalSpectralEnergy": float(MAX_NORMAL_SPECTRAL_ENERGY),
        "maxNormalSoundLevel": float(MAX_NORMAL_SOUND_LEVEL),
    }


def _abnormal_reasons(
    dominant_hz: float, energy: float, level: float, thresholds: dict
) -> list[str]:
    """List every threshold rule that the features break (empty = normal)."""
    reasons = []
    if not thresholds["normalFreqMinHz"] <= dominant_hz <= thresholds["normalFreqMaxHz"]:
        reasons.append(
            f"dominant frequency {dominant_hz:.2f} Hz is outside "
            f"{thresholds['normalFreqMinHz']:.0f}-{thresholds['normalFreqMaxHz']:.0f} Hz"
        )
    if energy > thresholds["maxNormalSpectralEnergy"]:
        reasons.append(
            f"spectral energy {energy:.4f} exceeds {thresholds['maxNormalSpectralEnergy']}"
        )
    if level > thresholds["maxNormalSoundLevel"]:
        reasons.append(
            f"synthetic sound level {level:.2f} exceeds {thresholds['maxNormalSoundLevel']}"
        )
    return reasons


def _downsample_spectrum(
    frequencies: np.ndarray, magnitudes: np.ndarray, max_points: int
) -> tuple[np.ndarray, np.ndarray]:
    """Keep at most ``max_points`` bins, preserving the peak of each block."""
    if frequencies.size <= max_points:
        return frequencies, magnitudes
    blocks = np.array_split(np.arange(frequencies.size), max_points)
    keep = np.array([block[np.argmax(magnitudes[block])] for block in blocks])
    return frequencies[keep], magnitudes[keep]


def _build_plot_data(
    signal: np.ndarray, sample_rate: float, frequencies: np.ndarray, magnitudes: np.ndarray
) -> dict:
    """Lightweight, JSON-serialisable data for the Plotly dashboard."""
    # Waveform: the first ~0.05 s, evenly decimated if it is still too long.
    n_wave = max(1, min(signal.size, int(round(PLOT_WAVEFORM_SECONDS * sample_rate))))
    step = max(1, int(math.ceil(n_wave / PLOT_MAX_WAVEFORM_POINTS)))
    wave_indices = np.arange(0, n_wave, step)
    time_axis = wave_indices / sample_rate
    waveform = signal[wave_indices]

    # Spectrum: 0 Hz up to min(1000 Hz, Nyquist); rfftfreq never exceeds Nyquist.
    max_frequency = min(PLOT_MAX_FREQUENCY_HZ, sample_rate / 2.0)
    in_band = frequencies <= max_frequency
    band_freqs, band_mags = _downsample_spectrum(
        frequencies[in_band], magnitudes[in_band], PLOT_MAX_SPECTRUM_POINTS
    )

    # .tolist() converts NumPy float64 values into native Python floats.
    return {
        "timeAxis": np.round(time_axis.astype(np.float64), 6).tolist(),
        "waveform": np.round(waveform.astype(np.float64), 6).tolist(),
        "frequenciesHz": np.round(band_freqs.astype(np.float64), 4).tolist(),
        "magnitudes": np.round(band_mags.astype(np.float64), 6).tolist(),
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def extract_sound_features(signal: np.ndarray, sample_rate: int) -> dict:
    """Extract FFT features from a synthetic audio signal and classify it.

    Args:
        signal: 1-D real numeric array (synthetic audio samples).
        sample_rate: Sample rate in Hz (> 0).

    Returns:
        Dictionary with dominantFrequencyHz, spectralEnergy, soundLevel,
        soundStatus, isSynthetic, thresholdsUsed and plotData.

    Raises:
        ValueError: If the signal or sample rate is invalid.
    """
    samples = _validate_signal(signal)
    rate = _validate_sample_rate(sample_rate)

    spec = _compute_spectrum(samples, rate)
    dominant_hz = _dominant_frequency(spec["frequencies"], spec["magnitudes"])
    energy = _spectral_energy(spec["spectrum"], spec["weights"], spec["window"])
    level = _sound_level(spec["centered"])

    thresholds = _current_thresholds()
    reasons = _abnormal_reasons(dominant_hz, energy, level, thresholds)
    status = SOUND_STATUS_ABNORMAL if reasons else SOUND_STATUS_NORMAL

    return {
        "dominantFrequencyHz": float(dominant_hz),
        "spectralEnergy": float(energy),
        "soundLevel": float(level),
        "soundStatus": status,
        "isSynthetic": True,
        "thresholdsUsed": thresholds,
        "plotData": _build_plot_data(
            samples, rate, spec["frequencies"], spec["magnitudes"]
        ),
    }


def _normalize_timestamp(timestamp_utc: str | None) -> str:
    """Return an ISO 8601 UTC timestamp like '2026-12-12T18:30:02Z'.

    ``None`` -> current UTC time. A supplied string is parsed with
    ``datetime.fromisoformat``; timestamps with an offset are converted to UTC
    and timestamps without an offset are assumed to already be UTC.
    """
    if timestamp_utc is None:
        moment = datetime.now(timezone.utc)
    else:
        if not isinstance(timestamp_utc, str) or not timestamp_utc.strip():
            raise ValueError("timestamp_utc must be an ISO 8601 string or None.")
        text = timestamp_utc.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            moment = datetime.fromisoformat(text)
        except ValueError as error:
            raise ValueError(
                f"timestamp_utc {timestamp_utc!r} is not a valid ISO 8601 timestamp."
            ) from error
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        moment = moment.astimezone(timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _feature_number(features: dict, key: str) -> float:
    """Read a feature as a native, finite, non-negative Python float."""
    if key not in features:
        raise ValueError(f"features is missing the required key {key!r}.")
    try:
        value = float(features[key])
    except (TypeError, ValueError) as error:
        raise ValueError(f"features[{key!r}] must be numeric.") from error
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"features[{key!r}] must be finite and >= 0, got {value}.")
    return value


def _feature_status(features: dict) -> str:
    status = features.get("soundStatus")
    if status not in ALLOWED_SOUND_STATUSES:
        raise ValueError(
            f"features['soundStatus'] must be 'NORMAL' or 'ABNORMAL', got {status!r}."
        )
    return status


def build_sound_features_payload(
    features: dict,
    scenario: str,
    device_id: str = "hive-01",
    timestamp_utc: str | None = None,
) -> dict:
    """Build the canonical 7-field payload for ``beehive/hive-01/sound/features``.

    This only prepares the payload; it does NOT publish anything to MQTT.
    """
    if not isinstance(device_id, str) or not device_id.strip():
        raise ValueError("device_id must be a non-empty string.")

    payload = {
        "deviceId": device_id,
        "timestampUtc": _normalize_timestamp(timestamp_utc),
        "scenario": _validate_scenario(scenario),
        "dominantFrequencyHz": _feature_number(features, "dominantFrequencyHz"),
        "spectralEnergy": _feature_number(features, "spectralEnergy"),
        "soundLevel": _feature_number(features, "soundLevel"),
        "soundStatus": _feature_status(features),
    }
    return payload


def build_sound_finding(
    features: dict,
    scenario: str,
    timestamp_utc: str | None = None,
) -> dict:
    """Build a sound finding for Member 6 (health index & swarming)."""
    _validate_scenario(scenario)
    status = _feature_status(features)
    dominant_hz = _feature_number(features, "dominantFrequencyHz")
    thresholds = features.get("thresholdsUsed") or _current_thresholds()
    freq_threshold = float(thresholds["normalFreqMaxHz"])

    if status == SOUND_STATUS_NORMAL:
        finding_status = "NORMAL"
        risk_factors: list[str] = []
        message = (
            "Synthetic sound analysis indicates a normal demo pattern "
            f"(scenario '{scenario}', synthetic audio, not real microphone data)."
        )
    else:
        finding_status = "WARNING"
        risk_factors = ["ABNORMAL_SOUND"]
        reasons = _abnormal_reasons(
            dominant_hz,
            _feature_number(features, "spectralEnergy"),
            _feature_number(features, "soundLevel"),
            thresholds,
        )
        detail = "; ".join(reasons) if reasons else "experimental thresholds exceeded"
        message = (
            "Synthetic sound analysis indicates an abnormal demo pattern "
            f"(scenario '{scenario}', synthetic audio, not real microphone data): "
            f"{detail}."
        )

    return {
        "status": finding_status,
        "riskFactors": risk_factors,
        "message": message,
        "observedValue": dominant_hz,
        "threshold": freq_threshold,
        "timestampUtc": _normalize_timestamp(timestamp_utc),
    }


def analyze_scenario(
    scenario: str,
    duration_seconds: float = 2.0,
    sample_rate: int = 4000,
    device_id: str = "hive-01",
    seed: int | None = None,
) -> dict:
    """Full pipeline: generate audio -> extract features -> payload -> finding."""
    audio_data = generate_audio(scenario, duration_seconds, sample_rate, seed)
    features = extract_sound_features(audio_data["signal"], audio_data["sampleRate"])
    # One timestamp so the payload and the finding describe the same moment.
    timestamp = _normalize_timestamp(None)
    payload = build_sound_features_payload(features, scenario, device_id, timestamp)
    finding = build_sound_finding(features, scenario, timestamp)
    return {
        "audio": audio_data,
        "features": features,
        "payload": payload,
        "finding": finding,
    }
