"""One place to configure logging so every module just does logging.getLogger(__name__)."""
import logging
import os


def setup_logging(level: str | None = None) -> None:
    level = (level or os.environ.get("SENTINEL_LOG_LEVEL", "INFO")).upper()
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
