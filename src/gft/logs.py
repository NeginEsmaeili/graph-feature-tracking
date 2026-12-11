"""
Progress messages of the pipeline: Python logging instead of print, so they can be turned up or
down without changing the code (Grogan, 5 Oct).

Each module logs to its own logger (logging.getLogger(__name__), for example "gft.stage1"). A
notebook calls setup_logging() once, in its Settings cell, with LOG_LEVEL from gft/settings.py:
  "INFO"     the usual progress and summary lines (default)
  "DEBUG"    also details such as one line per worker task
  "WARNING"  only warnings and errors
The messages are written to standard output as plain text, so they look like ordinary output.
Without setup_logging() (for example in the tests) only warnings and errors are shown.
"""
from __future__ import annotations

import logging
import sys

_HANDLER_NAME = "gft-stdout"


class _StdoutHandler(logging.StreamHandler):
    """Writes each message to sys.stdout as it is at that moment (Jupyter and pytest replace it)."""

    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, value):
        pass


def setup_logging(level: str | int = "INFO") -> None:
    """Shows the messages of every module under "gft" at `level` and above, as plain text on
    standard output. Calling it again only changes the level (no message is printed twice)."""
    logger = logging.getLogger("gft")
    logger.setLevel(level)
    if not any(h.get_name() == _HANDLER_NAME for h in logger.handlers):
        handler = _StdoutHandler()
        handler.set_name(_HANDLER_NAME)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.propagate = False
