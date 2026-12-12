"""Synthetic beehive-like audio generation (Member 4).

IMPORTANT: Every signal produced by this module is SYNTHETIC. It is built
mathematically from sine waves, Gaussian noise and amplitude modulation using
NumPy. It is NOT a real beehive recording and NOT an INMP441 microphone
reading (the INMP441 is not simulated in Wokwi).

The scenario parameters below are experimental signal-design choices made for
the demo. They are not measured biological characteristics of real bees.
"""

from __future__ import annotations

import math
from numbers import Real

import numpy as np

# The only scenario names allowed anywhere in the project.
ALLOWED_SCENARIOS: tuple[str, ...] = ("normal", "abnormal", "simulated_swarming")

DEFAULT_SAMPLE_RATE: int = 4000
DEFAULT_DURATION_SECONDS: float = 2.0
MIN_SAMPLE_RATE: int = 1000

SYNTHETIC_NOTE: str = (
    "Synthetic audio generated mathematically via NumPy; "
    "not a real microphone or INMP441 recording."
)

# Experimental signal design for each scenario.
#   components : (frequency in Hz, amplitude) pairs; the first one is the
#                intended dominant (primary) frequency.
#   noise_std  : standard deviation of the additive Gaussian noise.
#   am_depth   : amplitude-modulation depth (0 = no modulation).
#   am_rate_hz : amplitude-modulation rate (how fast the "buzz" swells).
SCENARIO_PARAMETERS: dict[str, dict] = {
    "normal": {
        "components": ((220.0, 0.15), (110.0, 0.06), (440.0, 0.05)),
        "noise_std": 0.02,
        "am_depth": 0.10,
        "am_rate_hz": 4.0,
    },
    "abnormal": {
        "components": (
            (360.0, 0.30),
            (180.0, 0.12),
            (720.0, 0.15),
            (540.0, 0.08),
        ),
        "noise_std": 0.06,
        "am_depth": 0.30,
        "am_rate_hz": 7.0,
    },
    "simulated_swarming": {
        "components": (
            (480.0, 0.45),
            (960.0, 0.25),
            (240.0, 0.12),
            (720.0, 0.10),
        ),
        "noise_std": 0.08,
        "am_depth": 0.45,
        "am_rate_hz": 11.0,
    },
}


def _validate_inputs(
    scenario: str, duration_seconds: float, sample_rate: int
) -> tuple[float, int, int]:
    """Check the generator inputs and return (duration, sample_rate, n_samples)."""
    if scenario not in ALLOWED_SCENARIOS:
        raise ValueError(
            f"Invalid scenario {scenario!r}. "
            f"Allowed scenarios are: {', '.join(ALLOWED_SCENARIOS)}."
        )

    if isinstance(duration_seconds, bool) or not isinstance(duration_seconds, Real):
        raise ValueError("duration_seconds must be a real number of seconds.")
    duration = float(duration_seconds)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(
            f"duration_seconds must be a finite value > 0, got {duration_seconds!r}."
        )

    if isinstance(sample_rate, bool) or not isinstance(sample_rate, Real):
        raise ValueError("sample_rate must be an integer number of Hz.")
    if not math.isfinite(float(sample_rate)) or float(sample_rate) != int(sample_rate):
        raise ValueError(f"sample_rate must be a whole number, got {sample_rate!r}.")
    rate = int(sample_rate)
    if rate < MIN_SAMPLE_RATE:
        raise ValueError(
            f"sample_rate must be at least {MIN_SAMPLE_RATE} Hz, got {rate} Hz."
        )

    n_samples = int(round(duration * rate))
    if n_samples < 1:
        raise ValueError(
            f"duration_seconds={duration} at sample_rate={rate} Hz produces no "
            "samples; increase the duration."
        )
    return duration, rate, n_samples


def generate_audio(
    scenario: str,
    duration_seconds: float = 2.0,
    sample_rate: int = 4000,
    seed: int | None = None,
) -> dict:
    """Generate a synthetic bee-like buzz signal for one scenario.

    The signal is:

        signal(t) = (1 + m * sin(2*pi*f_am*t + phi_am)) * sum_i A_i * sin(2*pi*f_i*t + phi_i)
                    + gaussian_noise(t)

    Components at or above the Nyquist frequency (sample_rate / 2) are skipped
    so that no aliasing is introduced at low sample rates.

    Args:
        scenario: "normal", "abnormal" or "simulated_swarming".
        duration_seconds: Signal length in seconds (must be > 0).
        sample_rate: Samples per second in Hz (must be >= 1000).
        seed: Optional seed for reproducible random phases and noise.

    Returns:
        Dictionary with the signal, its time axis and synthetic-data metadata.

    Raises:
        ValueError: If any argument is invalid.
    """
    duration, rate, n_samples = _validate_inputs(scenario, duration_seconds, sample_rate)
    params = SCENARIO_PARAMETERS[scenario]
    rng = np.random.default_rng(seed)
    nyquist_hz = rate / 2.0

    # Time axis in seconds: t_n = n / sample_rate.
    time_axis = np.arange(n_samples, dtype=np.float64) / rate

    # 1) Sum of sine-wave components (random phase per component).
    buzz = np.zeros(n_samples, dtype=np.float64)
    for frequency_hz, amplitude in params["components"]:
        phase = rng.uniform(0.0, 2.0 * np.pi)
        if frequency_hz >= nyquist_hz:
            continue  # cannot be represented safely at this sample rate
        buzz += amplitude * np.sin(2.0 * np.pi * frequency_hz * time_axis + phase)

    # 2) Mild amplitude modulation (the buzz slowly swells and fades).
    am_phase = rng.uniform(0.0, 2.0 * np.pi)
    envelope = 1.0 + params["am_depth"] * np.sin(
        2.0 * np.pi * params["am_rate_hz"] * time_axis + am_phase
    )

    # 3) Additive Gaussian background noise.
    noise = rng.normal(0.0, params["noise_std"], size=n_samples)

    signal = (envelope * buzz + noise).astype(np.float64)

    return {
        "signal": signal,
        "timeAxis": time_axis,
        "sampleRate": rate,
        "durationSeconds": duration,
        "scenario": scenario,
        "isSynthetic": True,
        "note": SYNTHETIC_NOTE,
    }
