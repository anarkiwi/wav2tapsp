# wav2tapsp

[![CI](https://github.com/anarkiwi/wav2tapsp/actions/workflows/ci.yml/badge.svg)](https://github.com/anarkiwi/wav2tapsp/actions/workflows/ci.yml)

Converts recordings of Commodore 64 cassette tapes into `.tap` files an emulator can read.

This is a thin wrapper around `tapeaudio` in
[vagrant-moses](https://github.com/anarkiwi/vagrant-moses), where the converter, the tape
decoders and [their documentation](https://github.com/anarkiwi/vagrant-moses/blob/main/docs/tap-files.md)
live.

## Use

```
$ pip install wav2tapsp
$ wav2tapsp recording.wav                     # writes recording.tap
$ wav2tapsp --cpufreq 1022727 recording.wav   # NTSC
$ vagrant-moses media extract recording.tap -o prg/
```

```python
import wav2tapsp

tap_bytes = wav2tapsp.read_wav_to_tap("recording.wav")
tap_bytes = wav2tapsp.wav_to_tap(samples, sample_rate)
```

For pulse lengths and waveform synthesis use `vagrant_moses.tapeaudio`.

## Develop

```
$ pip install -e ".[test]"
$ pytest -n auto --dist=worksteal
```
