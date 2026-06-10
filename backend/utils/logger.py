"""Logging utilities for structured application logs."""

import logging
from typing import Optional


class StructuredFormatter(logging.Formatter):
    """Format logs as: timestamp | level | module | message."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = self.formatTime(record, "%Y-%m-%d %H:%M:%S")
        return f"{timestamp} | {record.levelname} | {record.name} | {record.getMessage()}"


def get_logger(module_name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a configured module logger."""
    logger = logging.getLogger(module_name)
    logger.setLevel(level)

    if not logger.handlers:
        handler: Optional[logging.Handler] = logging.StreamHandler()
        handler.setFormatter(StructuredFormatter())
        logger.addHandler(handler)

    logger.propagate = False
    return logger
