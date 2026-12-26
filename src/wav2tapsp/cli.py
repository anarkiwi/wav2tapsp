"""The wav2tapsp command: ``vagrant-moses tape convert`` with wav2tapsp's options."""

import argparse

from vagrant_moses import cli

from wav2tapsp import DEFAULT_CPUFREQ, NTSC_CPUFREQ


def main(argv=None):
    """Convert a recording to a .tap file beside it."""
    parser = argparse.ArgumentParser(
        prog="wav2tapsp", description="Convert WAV file into a C64 .tap file"
    )
    parser.add_argument("wavfile", help="input WAV file")
    parser.add_argument(
        "--cpufreq",
        type=int,
        default=DEFAULT_CPUFREQ,
        choices=(DEFAULT_CPUFREQ, NTSC_CPUFREQ),
        help="CPU frequency in Hz: PAL (default) or NTSC",
    )
    args = parser.parse_args(argv)
    ntsc = ["--ntsc"] if args.cpufreq == NTSC_CPUFREQ else []
    return cli.main(["tape", "convert", *ntsc, "--", args.wavfile])
