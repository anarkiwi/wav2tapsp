# Copyright 2022 Josh Bailey (josh@vandervecken.com)

"""C64 BASIC and WAV fixtures using vagrant-moses KERNAL tape codecs."""

import struct
import wave

import numpy as np
from vagrant_moses import media, tape

# PAL CPU frequency in Hz (matches wav2tapsp's default).
CPU_FREQ = 985248

SHORT, MEDIUM, LONG = (n // 8 for n in (tape.SHORT, tape.MEDIUM, tape.LONG))
TAP_MAGIC = tape.SIGNATURE

# C64 BASIC starts at $0801.
BASIC_START = 0x0801

# A handful of BASIC V2 tokens (enough for the sample program).
TOK_GOTO = 0x89
TOK_PRINT = 0x99

HEADER_SIZE = tape.HEADER_BYTES


class DecodeError(Exception):
    """Raised when a pulse stream cannot be decoded as a C64 tape."""


# --------------------------------------------------------------------------
# BASIC PRG generation / validation
# --------------------------------------------------------------------------


def make_basic_prg(lines):
    """Build a tokenised C64 BASIC .prg from ``[(line_number, token_bytes), ...]``.

    Returns the full PRG image: 2-byte little-endian load address followed by
    the linked list of BASIC lines and a terminating null link.
    """
    body = bytearray()
    addr = BASIC_START
    for line_no, tokens in lines:
        tokens = bytes(tokens)
        # line = link(2) + line number(2) + tokens + end-of-line(0x00)
        line_len = 2 + 2 + len(tokens) + 1
        next_addr = addr + line_len
        body += struct.pack("<H", next_addr)
        body += struct.pack("<H", line_no)
        body += tokens
        body += b"\x00"
        addr = next_addr
    # null link terminates the program
    body += b"\x00\x00"
    return struct.pack("<H", BASIC_START) + bytes(body)


def sample_basic_prg():
    """A small but genuine, runnable C64 BASIC program."""
    line10 = bytes([TOK_PRINT]) + b'"HELLO, WORLD!"'
    line20 = bytes([TOK_GOTO]) + b" 10"
    return make_basic_prg([(10, line10), (20, line20)])


def parse_basic_prg(prg):
    """Walk a tokenised BASIC PRG, returning ``[(line_number, token_bytes), ...]``.

    Validates the line-link structure (each line's link must point at the next
    line, the program must end with a null link). Raises ``ValueError`` if the
    bytes are not a structurally valid BASIC program.
    """
    if len(prg) < 2:
        raise ValueError("PRG too short")
    load = prg[0] | (prg[1] << 8)
    mem = prg[2:]
    lines = []
    pos = 0
    addr = load
    while True:
        if pos + 2 > len(mem):
            raise ValueError("truncated link pointer")
        link = mem[pos] | (mem[pos + 1] << 8)
        if link == 0:
            break
        if pos + 4 > len(mem):
            raise ValueError("truncated line header")
        line_no = mem[pos + 2] | (mem[pos + 3] << 8)
        k = pos + 4
        while k < len(mem) and mem[k] != 0:
            k += 1
        if k >= len(mem):
            raise ValueError("unterminated BASIC line")
        tokens = bytes(mem[pos + 4 : k])
        expected_link = addr + (k + 1 - pos)
        if link != expected_link:
            raise ValueError(
                f"bad line link: got ${link:04x} want ${expected_link:04x}"
            )
        lines.append((line_no, tokens))
        addr = link
        pos = k + 1
    return lines


# --------------------------------------------------------------------------
# TAP container (shared with the fast-loader formats)
# --------------------------------------------------------------------------


def wrap_tap(pulses):
    """Wrap a list/array of TAP pulse bytes in a C64-TAPE-RAW (version 0) file."""
    units = np.frombuffer(bytes(bytearray(pulses)), np.uint8).astype(np.int64)
    return tape.write_tap(np.where(units, units * 8, tape.V0_OVERFLOW), version=0)


def parse_tap(tap_bytes):
    """Read version zero pulse bytes, including overflow markers."""
    try:
        parsed = tape.parse_tap(tap_bytes)
    except ValueError as exc:
        raise DecodeError(str(exc)) from exc
    if parsed.version != 0:
        raise DecodeError("expected version zero")
    return (parsed.durations // 8).astype(np.uint8).tolist()


# --------------------------------------------------------------------------
# TAP -> WAV (synthesise audio)
# --------------------------------------------------------------------------


def tap_pulses_to_samples(
    pulses, samplerate, cpufreq=CPU_FREQ, amplitude=20000, waveform="square"
):
    """Render TAP pulses as an int16 sample array.

    Each pulse becomes one full wave cycle whose period is ``pulse * 8 / cpufreq``
    seconds, so every pulse boundary is a single rising zero crossing -- exactly
    what wav2tapsp measures.

    waveform='square' produces a hard square wave (isolates timing, used for the
    sample-rate study). waveform='sine' produces one sine cycle per pulse (a more
    realistic model of tape audio, used for the resolution study).
    """
    p = np.asarray(pulses, dtype=np.float64)
    dur_n = p * 8.0 / cpufreq * samplerate  # samples per pulse (float)
    starts = np.empty(len(p) + 1)
    starts[0] = 0.0
    np.cumsum(dur_n, out=starts[1:])
    total = int(np.ceil(starts[-1]))
    n = np.arange(total)
    idx = np.searchsorted(starts, n, side="right") - 1
    np.clip(idx, 0, len(p) - 1, out=idx)
    within = n - starts[idx]
    phase = within / dur_n[idx]  # 0..1 within the pulse
    if waveform == "square":
        samples = np.where(phase < 0.5, amplitude, -amplitude)
    elif waveform == "sine":
        samples = amplitude * np.sin(2.0 * np.pi * phase)
    else:
        raise ValueError(f"unknown waveform {waveform!r}")
    return np.round(samples).astype(np.int16)


def quantize_resolution(samples, bits, amplitude=20000):
    """Requantise a signed sample array to ``bits`` bits of amplitude resolution.

    Uses a mid-rise quantiser with no exact zero level, so ``bits == 1`` reduces
    to the sign of the signal (the coarsest representation that still preserves
    zero crossings). Returns an int16 array.
    """
    if bits < 1:
        raise ValueError("bits must be >= 1")
    step = 2.0 * amplitude / (2**bits)
    q = (np.floor(np.asarray(samples, dtype=np.float64) / step) + 0.5) * step
    q = np.clip(q, -amplitude, amplitude)
    return np.round(q).astype(np.int16)


def write_wav(path, samples, samplerate):
    """Write a mono 16-bit PCM WAV file (readable by scipy.io.wavfile)."""
    with wave.Wave_write(path) as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(samplerate)
        w.writeframes(np.asarray(samples, dtype="<i2").tobytes())


# --------------------------------------------------------------------------
# PRG -> TAP (encode, standard ROM format)
# --------------------------------------------------------------------------


def prg_to_tap(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    prg,
    name="WAV2TAPSP",
    file_type=1,
    copies=2,
    first_leader=1500,
    mid_leader=400,
    trailer=400,
):
    """Encode a PRG as a C64 ROM-format .tap file (returns bytes).

    A header block (load/end address + name) and the program data block are each
    written ``copies`` times, exactly as the C64 ROM SAVE routine does.
    """
    if len(prg) < 2:
        raise ValueError("PRG too short")
    start = prg[0] | (prg[1] << 8)
    data = prg[2:]
    end = start + len(data)
    header = tape.kernal_header(
        start, end & 0xFFFF, name.encode("ascii")[:16], file_type
    )
    parts = []
    for payload in (header, data):
        for copy in range(copies):
            parts.extend(
                (
                    np.full(first_leader if not parts else mid_leader, tape.SHORT),
                    tape.kernal_block(payload, repeat=copy > 0),
                )
            )
    parts.append(np.full(trailer, tape.SHORT))
    return tape.write_tap(np.concatenate(parts), version=0)


def pulses_to_prg(pulses):
    """Decode a list of TAP pulse bytes back into a PRG image."""
    return tap_to_prg(wrap_tap(pulses))


def tap_to_prg(tap_bytes):
    """Recover the first standard KERNAL program."""
    try:
        records = media.read_tap(tap_bytes)
    except media.MediaError as exc:
        raise DecodeError(str(exc)) from exc
    for record in records:
        if not record.error:
            return record.data
    raise DecodeError(records[0].error if records else "missing KERNAL program")
