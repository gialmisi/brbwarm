"""Thin command-line entry points invoked by Snakemake."""

import argparse
from collections.abc import Sequence

from brbwarm import __version__


def build_parser() -> argparse.ArgumentParser:
    """Return the top-level argument parser.

    Returns:
        A parser with one subcommand per pipeline stage.
    """
    parser = argparse.ArgumentParser(prog="brbwarm", description=__doc__)
    parser.add_argument("--version", action="version", version=f"brbwarm {__version__}")
    parser.add_subparsers(dest="command", metavar="COMMAND")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv: Arguments to parse. Defaults to ``sys.argv[1:]``.

    Returns:
        A process exit status.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 1
    return 0
