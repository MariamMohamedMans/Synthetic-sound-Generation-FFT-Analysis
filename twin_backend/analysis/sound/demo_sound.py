"""Demo for Member 4: synthetic sound generation and FFT analysis.

Run from the project root with:

    python -m twin_backend.analysis.sound.demo_sound

It analyses the three scenarios with a fixed seed (42), saves the canonical
7-field JSON payloads and the PNG plots under ``samples/``, and prints a
summary table. All audio is SYNTHETIC (not real microphone data).
"""

from __future__ import annotations

import json
from pathlib import Path

from .audio_generator import ALLOWED_SCENARIOS, SYNTHETIC_NOTE
from .fft_analysis import analyze_scenario
from .sound_plots import (
    SYNTHETIC_DISCLAIMER,
    plot_scenario_waveform_and_fft,
    plot_scenarios_comparison,
)

DEMO_SEED = 42
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"
PLOTS_DIR = SAMPLES_DIR / "plots"


def _save_payload(payload: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _print_summary(results: dict) -> None:
    header = (
        f"{'Scenario':<20} | {'Dominant Freq (Hz)':>18} | {'Spectral Energy':>15} | "
        f"{'Synthetic Sound Level':>21} | {'Sound Status':<12}"
    )
    print(header)
    print("-" * len(header))
    for scenario, result in results.items():
        payload = result["payload"]
        print(
            f"{scenario:<20} | {payload['dominantFrequencyHz']:>18.2f} | "
            f"{payload['spectralEnergy']:>15.6f} | {payload['soundLevel']:>21.2f} | "
            f"{payload['soundStatus']:<12}"
        )


def run_demo() -> dict:
    """Run the full demo and return the analysis results per scenario."""
    print("=" * 60)
    print("Member 4 - Synthetic Sound Generation & FFT Analysis demo")
    print(SYNTHETIC_DISCLAIMER)
    print(SYNTHETIC_NOTE)
    print("=" * 60)

    results: dict = {}
    written_files: list[Path] = []

    for scenario in ALLOWED_SCENARIOS:
        result = analyze_scenario(scenario, seed=DEMO_SEED)
        results[scenario] = result
        written_files.append(_save_payload(result["payload"], SAMPLES_DIR / f"{scenario}.json"))
        written_files.append(
            plot_scenario_waveform_and_fft(
                result["audio"],
                result["features"],
                PLOTS_DIR / f"{scenario}_waveform_fft.png",
            )
        )

    written_files.append(
        plot_scenarios_comparison(results, PLOTS_DIR / "scenarios_comparison.png")
    )

    print()
    _print_summary(results)
    print()
    print("Generated files:")
    for path in written_files:
        print(f"  {path}")
    return results


if __name__ == "__main__":
    run_demo()
