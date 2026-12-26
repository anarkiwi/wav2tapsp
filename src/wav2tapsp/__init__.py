"""wav2tapsp: cassette recordings to C64 TAP images, by vagrant_moses.tapeaudio."""

import numpy as np
from vagrant_moses import tapeaudio
from vagrant_moses.tape import C64, CLOCKS

__version__ = "0.3.0"

PAL_CPUFREQ, NTSC_CPUFREQ = CLOCKS[C64]
DEFAULT_CPUFREQ = PAL_CPUFREQ


def _to_tap(pulses, cpufreq):
    return tapeaudio.to_tap(pulses, video=int(cpufreq == NTSC_CPUFREQ))


def wav_to_tap(x, sr, cpufreq=DEFAULT_CPUFREQ):
    """PCM samples (frames, or frames by channels) as the bytes of a .tap file."""
    x = np.asarray(x)
    mono = x if x.ndim == 1 else x.mean(axis=1)
    return _to_tap(tapeaudio.pulses(mono, sr, cpufreq), cpufreq)


def read_wav_to_tap(wavfile, cpufreq=DEFAULT_CPUFREQ):
    """The sound file ``wavfile`` as the bytes of a .tap file."""
    return _to_tap(tapeaudio.read_audio(wavfile, cpufreq), cpufreq)


__all__ = ["DEFAULT_CPUFREQ", "read_wav_to_tap", "wav_to_tap"]
