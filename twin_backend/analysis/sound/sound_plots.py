"""Matplotlib visualisations for synthetic sound analysis (Member 4).

Every figure produced here carries the disclaimer
"Synthetic / Simulated Audio (Not Real Microphone Data)".
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend: works on headless machines

import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)
import numpy as np  # noqa: E402

SYNTHETIC_DISCLAIMER = "Synthetic / Simulated Audio (Not Real Microphone Data)"
WAVEFORM_ZOOM_SECONDS = 0.05
MAX_PLOT_FREQUENCY_HZ = 1000.0

SCENARIO_ORDER = ("normal", "abnormal", "simulated_swarming")
SCENARIO_LABELS = {
    "normal": "Normal",
    "abnormal": "Abnormal",
    "simulated_swarming": "Simulated swarming",
}
SCENARIO_COLORS = {
    "normal": "tab:green",
    "abnormal": "tab:orange",
    "simulated_swarming": "tab:red",
}


def _waveform_slice(audio_data: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (time in ms, samples) for the first ~0.05 s of the signal."""
    signal = np.asarray(audio_data["signal"], dtype=np.float64)
    time_axis = np.asarray(audio_data["timeAxis"], dtype=np.float64)
    n_zoom = max(1, int(round(WAVEFORM_ZOOM_SECONDS * audio_data["sampleRate"])))
    return time_axis[:n_zoom] * 1000.0, signal[:n_zoom]


def _spectrum(features: dict, sample_rate: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (frequencies, magnitudes, upper frequency limit) from plotData."""
    plot_data = features["plotData"]
    max_frequency = min(MAX_PLOT_FREQUENCY_HZ, sample_rate / 2.0)
    return (
        np.asarray(plot_data["frequenciesHz"], dtype=np.float64),
        np.asarray(plot_data["magnitudes"], dtype=np.float64),
        max_frequency,
    )


def _prepare_output(output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_scenario_waveform_and_fft(
    audio_data: dict,
    features: dict,
    output_path: str | Path,
) -> Path:
    """Save a waveform (top) + FFT spectrum (bottom) figure for one scenario."""
    path = _prepare_output(output_path)
    scenario = audio_data["scenario"]
    label = SCENARIO_LABELS.get(scenario, scenario)
    color = SCENARIO_COLORS.get(scenario, "tab:blue")
    dominant_hz = float(features["dominantFrequencyHz"])

    time_ms, samples = _waveform_slice(audio_data)
    freqs, mags, max_frequency = _spectrum(features, audio_data["sampleRate"])

    fig, (ax_wave, ax_fft) = plt.subplots(2, 1, figsize=(11, 8))
    fig.suptitle(
        f"Scenario: {label} - Waveform and FFT Spectrum\n{SYNTHETIC_DISCLAIMER}",
        fontsize=14,
        fontweight="bold",
    )

    # Top: zoomed time-domain waveform.
    ax_wave.plot(time_ms, samples, color=color, linewidth=1.2, label="Synthetic signal")
    ax_wave.set_title(f"Time-domain waveform (first {WAVEFORM_ZOOM_SECONDS * 1000:.0f} ms)")
    ax_wave.set_xlabel("Time (ms)")
    ax_wave.set_ylabel("Amplitude (arbitrary units)")
    ax_wave.grid(True, alpha=0.3)
    ax_wave.legend(loc="upper right")

    # Bottom: FFT magnitude spectrum with the dominant frequency marked.
    ax_fft.plot(freqs, mags, color=color, linewidth=1.2, label="FFT magnitude (Hann window)")
    ax_fft.axvline(
        dominant_hz,
        color="black",
        linestyle="--",
        linewidth=1.2,
        alpha=0.7,
        zorder=1,
        label=f"Dominant frequency = {dominant_hz:.2f} Hz",
    )
    peak = float(mags.max()) if mags.size else 0.0
    ax_fft.annotate(
        f"{dominant_hz:.2f} Hz",
        xy=(dominant_hz, peak),
        xytext=(dominant_hz + 0.04 * max_frequency, peak * 0.9),
        arrowprops={"arrowstyle": "->", "color": "black"},
        fontsize=11,
    )
    ax_fft.set_xlim(0, max_frequency)
    ax_fft.set_ylim(0, peak * 1.15 if peak > 0 else 1.0)
    ax_fft.set_title(
        f"Frequency spectrum (0-{max_frequency:.0f} Hz) | "
        f"Spectral energy = {features['spectralEnergy']:.4f} | "
        f"Synthetic level = {features['soundLevel']:.2f} | "
        f"Status = {features['soundStatus']}",
        fontsize=10,
    )
    ax_fft.set_xlabel("Frequency (Hz)")
    ax_fft.set_ylabel("Magnitude (amplitude units)")
    ax_fft.grid(True, alpha=0.3)
    ax_fft.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_scenarios_comparison(results: dict, output_path: str | Path) -> Path:
    """Save a 3-row comparison (waveform | spectrum) of all scenarios."""
    path = _prepare_output(output_path)
    scenarios = [name for name in SCENARIO_ORDER if name in results]
    if not scenarios:
        raise ValueError("results must contain at least one known scenario.")

    fig, axes = plt.subplots(
        len(scenarios), 2, figsize=(14, 3.4 * len(scenarios)),
        sharex="col", sharey="col", squeeze=False,
    )
    fig.suptitle(
        f"Scenario Comparison - Waveform and FFT Spectrum\n{SYNTHETIC_DISCLAIMER}",
        fontsize=14,
        fontweight="bold",
    )

    for row, scenario in enumerate(scenarios):
        audio_data = results[scenario]["audio"]
        features = results[scenario]["features"]
        label = SCENARIO_LABELS[scenario]
        color = SCENARIO_COLORS[scenario]
        dominant_hz = float(features["dominantFrequencyHz"])
        time_ms, samples = _waveform_slice(audio_data)
        freqs, mags, max_frequency = _spectrum(features, audio_data["sampleRate"])

        ax_wave, ax_fft = axes[row]
        ax_wave.plot(time_ms, samples, color=color, linewidth=1.0)
        ax_wave.set_title(f"{label} - waveform (status: {features['soundStatus']})")
        ax_wave.set_ylabel("Amplitude (a.u.)")
        ax_wave.grid(True, alpha=0.3)

        ax_fft.plot(freqs, mags, color=color, linewidth=1.0, label="FFT magnitude")
        ax_fft.axvline(
            dominant_hz, color="black", linestyle="--", linewidth=1.0,
            alpha=0.7, zorder=1, label=f"Dominant = {dominant_hz:.1f} Hz",
        )
        ax_fft.set_xlim(0, max_frequency)
        ax_fft.set_title(
            f"{label} - spectrum (energy {features['spectralEnergy']:.4f}, "
            f"level {features['soundLevel']:.1f})"
        )
        ax_fft.set_ylabel("Magnitude")
        ax_fft.grid(True, alpha=0.3)
        ax_fft.legend(loc="upper right", fontsize=9)

    axes[-1][0].set_xlabel(f"Time (ms, first {WAVEFORM_ZOOM_SECONDS * 1000:.0f} ms)")
    axes[-1][1].set_xlabel("Frequency (Hz)")

    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
