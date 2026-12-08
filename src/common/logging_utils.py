"""One logging format for every module and entry point."""
from __future__ import annotations

import logging

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Return a logger that writes to stderr with a consistent format (configured once)."""
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(level=logging.INFO, format=_FORMAT, datefmt="%H:%M:%S")
        # py4j is extremely chatty at INFO level.
        logging.getLogger("py4j").setLevel(logging.WARNING)
    return logging.getLogger(name)
