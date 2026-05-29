"""Backward-compatible wrapper for the typoed module name."""

from collatz import *  # noqa: F401,F403


if __name__ == "__main__":
    from collatz import main

    raise SystemExit(main())
