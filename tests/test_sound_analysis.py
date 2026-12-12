"""Unit tests for Member 4: synthetic sound generation & FFT analysis.

All audio used here is synthetic. No microphone, MQTT, Wokwi or external
service is needed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

# Make the project root importable when running plain `pytest`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from twin_backend.analysis.sound import (  # noqa: E402
    analyze_scenario,
    build_sound_features_payload,
    build_sound_finding,
    extract_sound_features,
    generate_audio,
)
from twin_backend.analysis.sound.audio_generator import SYNTHETIC_NOTE  # noqa: E402
from twin_backend.analysis.sound.sound_plots import (  # noqa: E402
    plot_scenario_waveform_and_fft,
    plot_scenarios_comparison,
)

SCENARIOS = ("normal", "abnormal", "simulated_swarming")
SEED = 42
CANONICAL_KEYS = {
    "deviceId",
    "timestampUtc",
    "scenario",
    "dominantFrequencyHz",
    "spectralEnergy",
    "soundLevel",
    "soundStatus",
}
FIXED_TIMESTAMP = "2026-12-12T18:30:02Z"


@pytest.fixture(scope="module")
def scenario_results() -> dict:
    """Analyse every scenario once (fixed seed) and share the results."""
    return {name: analyze_scenario(name, seed=SEED) for name in SCENARIOS}


def _is_utc_timestamp(value: object) -> bool:
    from datetime import datetime

    if not isinstance(value, str) or not value.endswith("Z"):
        return False
    datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")  # raises if malformed
    return True


# --------------------------------------------------------------------------
# Test 1: audio generation output
# --------------------------------------------------------------------------
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_generate_audio_output(scenario: str) -> None:
    audio = generate_audio(scenario, duration_seconds=2.0, sample_rate=4000, seed=SEED)
    signal = audio["signal"]

    assert set(audio) == {
        "signal", "timeAxis", "sampleRate", "durationSeconds",
        "scenario", "isSynthetic", "note",
    }
    assert isinstance(signal, np.ndarray)
    assert signal.ndim == 1
    assert signal.dtype == np.float64
    assert len(signal) == int(round(2.0 * 4000)) == 8000
    assert np.all(np.isfinite(signal))
    assert len(audio["timeAxis"]) == len(signal)
    assert audio["timeAxis"][0] == 0.0
    assert audio["timeAxis"][1] == pytest.approx(1 / 4000)
    assert isinstance(audio["sampleRate"], int)
    assert audio["scenario"] == scenario
    assert audio["isSynthetic"] is True
    assert audio["note"] == SYNTHETIC_NOTE


def test_generate_audio_positional_arguments() -> None:
    audio = generate_audio("normal", 2.0, 4000)
    assert len(audio["signal"]) == 8000
    assert audio["sampleRate"] == 4000
    assert audio["durationSeconds"] == 2.0


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_generate_audio_minimum_sample_rate(scenario: str) -> None:
    audio = generate_audio(scenario, 2.0, 1000, seed=SEED)
    features = extract_sound_features(audio["signal"], audio["sampleRate"])
    assert len(audio["signal"]) == 2000
    assert np.all(np.isfinite(audio["signal"]))
    assert max(features["plotData"]["frequenciesHz"]) <= 500.0
    expected_primary = {"normal": 220.0, "abnormal": 360.0, "simulated_swarming": 480.0}
    assert abs(features["dominantFrequencyHz"] - expected_primary[scenario]) <= 2.0


# --------------------------------------------------------------------------
# Test 2: audio generator validation
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs",
    [
        {"scenario": "swarming"},
        {"scenario": "Normal"},
        {"scenario": "normal", "duration_seconds": 0},
        {"scenario": "normal", "duration_seconds": -1.0},
        {"scenario": "normal", "sample_rate": 999},
        {"scenario": "normal", "duration_seconds": 0.0001, "sample_rate": 1000},
    ],
)
def test_generate_audio_validation(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        generate_audio(**kwargs)


# --------------------------------------------------------------------------
# Test 3: FFT dominant-frequency accuracy (independent of the generator)
# --------------------------------------------------------------------------
def test_fft_detects_pure_250hz_sine() -> None:
    sample_rate = 4000
    t = np.arange(8000) / sample_rate
    signal = 0.5 * np.sin(2 * np.pi * 250.0 * t)
    features = extract_sound_features(signal, sample_rate)

    assert abs(features["dominantFrequencyHz"] - 250.0) <= 2.0
    # Parseval: energy of a sine of amplitude A is about A^2 / 2.
    assert features["spectralEnergy"] == pytest.approx(0.125, rel=0.01)


@pytest.mark.parametrize("n_samples", [1, 2, 3, 7, 8, 9])
def test_fft_handles_very_short_signals(n_samples: int) -> None:
    signal = np.linspace(-1.0, 1.0, n_samples)
    features = extract_sound_features(signal, 4000)
    assert features["dominantFrequencyHz"] >= 0.0
    assert features["spectralEnergy"] >= 0.0
    assert np.isfinite(features["soundLevel"])
    json.dumps(features)


def test_fft_silent_signal_has_no_dominant_frequency() -> None:
    features = extract_sound_features(np.zeros(100), 4000)
    assert features["dominantFrequencyHz"] == 0.0
    assert features["spectralEnergy"] == 0.0
    assert features["soundLevel"] == 0.0


# --------------------------------------------------------------------------
# Test 4: FFT input validation
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "signal, sample_rate",
    [
        (np.array([]), 4000),
        (np.zeros((10, 2)), 4000),
        (np.array([0.1, np.nan, 0.2]), 4000),
        (np.array([0.1, np.inf, 0.2]), 4000),
        (np.ones(10), 0),
        (np.ones(10), -4000),
        (["a", "b", "c"], 4000),
        (np.array([1 + 2j, 3 + 4j]), 4000),
    ],
)
def test_fft_input_validation(signal: object, sample_rate: int) -> None:
    with pytest.raises(ValueError):
        extract_sound_features(signal, sample_rate)


# --------------------------------------------------------------------------
# Test 5: scenario differentiation and determinism
# --------------------------------------------------------------------------
def test_scenario_classification(scenario_results: dict) -> None:
    assert scenario_results["normal"]["features"]["soundStatus"] == "NORMAL"
    assert scenario_results["abnormal"]["features"]["soundStatus"] == "ABNORMAL"
    assert scenario_results["simulated_swarming"]["features"]["soundStatus"] == "ABNORMAL"


def test_swarming_higher_than_normal(scenario_results: dict) -> None:
    normal = scenario_results["normal"]["features"]
    swarming = scenario_results["simulated_swarming"]["features"]
    assert swarming["dominantFrequencyHz"] > normal["dominantFrequencyHz"]
    assert swarming["spectralEnergy"] > normal["spectralEnergy"]


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_same_seed_is_deterministic(scenario: str) -> None:
    first = generate_audio(scenario, seed=SEED)["signal"]
    second = generate_audio(scenario, seed=SEED)["signal"]
    other = generate_audio(scenario, seed=SEED + 1)["signal"]
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)


# --------------------------------------------------------------------------
# Test 6: canonical JSON payload
# --------------------------------------------------------------------------
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_canonical_payload(scenario_results: dict, scenario: str) -> None:
    payload = scenario_results[scenario]["payload"]

    assert set(payload) == CANONICAL_KEYS
    assert len(payload) == 7
    assert payload["deviceId"] == "hive-01"
    assert _is_utc_timestamp(payload["timestampUtc"])
    assert payload["scenario"] == scenario
    for key in ("dominantFrequencyHz", "spectralEnergy", "soundLevel"):
        assert type(payload[key]) is float
    assert payload["dominantFrequencyHz"] >= 0.0
    assert payload["spectralEnergy"] >= 0.0
    assert payload["soundStatus"] in ("NORMAL", "ABNORMAL")
    assert json.loads(json.dumps(payload)) == payload


def test_payload_builder_options_and_validation(scenario_results: dict) -> None:
    features = scenario_results["normal"]["features"]

    payload = build_sound_features_payload(
        features, "normal", device_id="hive-02", timestamp_utc="2026-12-12T20:30:02+02:00"
    )
    assert payload["deviceId"] == "hive-02"
    assert payload["timestampUtc"] == "2026-12-12T18:30:02Z"
    assert set(payload) == CANONICAL_KEYS

    with pytest.raises(ValueError):
        build_sound_features_payload(features, "swarming")
    with pytest.raises(ValueError):
        build_sound_features_payload(features, "normal", timestamp_utc="not-a-date")
    with pytest.raises(ValueError):
        build_sound_features_payload({**features, "soundStatus": "WARNING"}, "normal")


def test_payload_converts_numpy_scalars() -> None:
    features = {
        "dominantFrequencyHz": np.float64(220.0),
        "spectralEnergy": np.float32(0.01),
        "soundLevel": np.int64(61),
        "soundStatus": "NORMAL",
    }
    payload = build_sound_features_payload(features, "normal", timestamp_utc=FIXED_TIMESTAMP)
    for key in ("dominantFrequencyHz", "spectralEnergy", "soundLevel"):
        assert type(payload[key]) is float
    json.dumps(payload)


# --------------------------------------------------------------------------
# Test 7: plot data structure
# --------------------------------------------------------------------------
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_plot_data_structure(scenario_results: dict, scenario: str) -> None:
    features = scenario_results[scenario]["features"]
    plot_data = features["plotData"]

    assert set(plot_data) == {"timeAxis", "waveform", "frequenciesHz", "magnitudes"}
    for values in plot_data.values():
        assert isinstance(values, list)
        assert len(values) > 0
        assert all(type(value) is float for value in values)
    assert len(plot_data["timeAxis"]) == len(plot_data["waveform"])
    assert len(plot_data["frequenciesHz"]) == len(plot_data["magnitudes"])
    assert max(plot_data["frequenciesHz"]) <= 1000.0
    json.dumps(plot_data)

    assert features["isSynthetic"] is True
    assert features["thresholdsUsed"]["normalFreqMaxHz"] == 280.0


# --------------------------------------------------------------------------
# Test 8: analysis finding
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "scenario, expected_status, expected_risks",
    [
        ("normal", "NORMAL", []),
        ("abnormal", "WARNING", ["ABNORMAL_SOUND"]),
        ("simulated_swarming", "WARNING", ["ABNORMAL_SOUND"]),
    ],
)
def test_sound_finding(
    scenario_results: dict, scenario: str, expected_status: str, expected_risks: list
) -> None:
    features = scenario_results[scenario]["features"]
    finding = scenario_results[scenario]["finding"]

    assert set(finding) == {
        "status", "riskFactors", "message", "observedValue", "threshold", "timestampUtc",
    }
    assert finding["status"] == expected_status
    assert finding["riskFactors"] == expected_risks
    assert isinstance(finding["message"], str)
    assert "synthetic" in finding["message"].lower()
    assert finding["observedValue"] == features["dominantFrequencyHz"]
    assert finding["threshold"] == 280.0
    assert _is_utc_timestamp(finding["timestampUtc"])
    json.dumps(finding)

    explicit = build_sound_finding(features, scenario, FIXED_TIMESTAMP)
    assert explicit["timestampUtc"] == FIXED_TIMESTAMP


# --------------------------------------------------------------------------
# Test 9: plot generation smoke tests
# --------------------------------------------------------------------------
def test_plot_scenario_waveform_and_fft(scenario_results: dict, tmp_path: Path) -> None:
    result = scenario_results["normal"]
    output = tmp_path / "nested" / "normal_waveform_fft.png"
    path = plot_scenario_waveform_and_fft(result["audio"], result["features"], output)

    assert isinstance(path, Path)
    assert path.exists()
    assert path.suffix == ".png"
    assert path.stat().st_size > 0


def test_plot_scenarios_comparison(scenario_results: dict, tmp_path: Path) -> None:
    path = plot_scenarios_comparison(scenario_results, tmp_path / "comparison.png")

    assert path.exists()
    assert path.suffix == ".png"
    assert path.stat().st_size > 0
