"""A KERNAL program through a recording and back, by each of the wrapper's entry points."""

import subprocess
import sys

import numpy as np
import pytest
import soundfile
from vagrant_moses import media, tape, tapeaudio

import wav2tapsp
from wav2tapsp import cli

RATE = 48000
PRG = b"\x01\x08" + bytes(range(100))
PULSES = tape.kernal_tape(PRG, b"DEMO", leader=100, data_leader=100)


def _stereo(clock):
    wave = tapeaudio.render(PULSES, RATE, clock)
    return np.stack((wave, wave / 2), axis=1)


def _check(image, ntsc):
    assert tape.parse_tap(image).video == ntsc
    assert [f.data for f in media.read_tap(image)] == [PRG]


@pytest.mark.parametrize("ntsc", [False, True])
def test_library_and_command(tmp_path, monkeypatch, ntsc):
    """Samples, a file and the command agree for either video standard."""
    monkeypatch.chdir(tmp_path)
    clock = tape.CLOCKS[tape.C64][ntsc]
    stereo = _stereo(clock)
    _check(wav2tapsp.wav_to_tap(stereo, RATE, clock), ntsc)
    _check(wav2tapsp.wav_to_tap(stereo[:, 0], RATE, clock), ntsc)
    soundfile.write("-side.wav", stereo, RATE)
    image = wav2tapsp.read_wav_to_tap("-side.wav", clock)
    _check(image, ntsc)
    assert not cli.main(["--cpufreq", str(clock), "--", "-side.wav"])
    assert (tmp_path / "-side.tap").read_bytes() == image


def test_module_defaults_to_pal(tmp_path):
    """``python -m wav2tapsp`` writes a PAL image beside the recording."""
    path = tmp_path / "side.wav"
    soundfile.write(path, _stereo(wav2tapsp.DEFAULT_CPUFREQ), RATE)
    subprocess.run([sys.executable, "-m", "wav2tapsp", str(path)], check=True)
    _check(path.with_suffix(".tap").read_bytes(), False)


def test_unknown_clock_is_refused():
    """Only clocks a TAP header can name are accepted."""
    with pytest.raises(SystemExit):
        cli.main(["side.wav", "--cpufreq", "1000000"])
