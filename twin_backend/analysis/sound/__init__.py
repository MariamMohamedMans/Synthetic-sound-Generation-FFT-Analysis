"""Member 4 - Synthetic Sound Generation & FFT Analysis.

All audio handled by this package is synthetic (generated with NumPy); it is
not real microphone or INMP441 data.
"""

from .audio_generator import generate_audio
from .fft_analysis import (
    analyze_scenario,
    build_sound_features_payload,
    build_sound_finding,
    extract_sound_features,
)

__all__ = [
    "generate_audio",
    "extract_sound_features",
    "build_sound_features_payload",
    "build_sound_finding",
    "analyze_scenario",
]
