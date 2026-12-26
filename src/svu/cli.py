"""Command line entry point. Subcommands are added as the pieces land."""

from __future__ import annotations

import argparse
import sys

from svu import __version__


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="svu", description=__doc__)
    p.add_argument("--version", action="version", version=f"svu {__version__}")
    p.add_subparsers(dest="command")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
