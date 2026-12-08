import logging
import os
from contextvars import ContextVar
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

import colorlog
from from_root import from_root

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")


class _RequestIdFilter(logging.Filter):
    """Injects the current request_id from contextvars into every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def sanitize_for_log(value: object, max_len: int = 500) -> str:
    """Strip CR/LF/control characters and truncate to prevent log injection."""
    cleaned = str(value).replace("\r", " ").replace("\n", " ").replace("\t", " ")
    return cleaned[:max_len]


def _get_project_root() -> str:
    try:
        return str(from_root())
    except Exception:
        return str(Path(__file__).resolve().parents[3])


def get_current_timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d-%H-%M-%S")


LOGS_DIR: str = "logs"
LOG_FILE_FORMAT: str = "vigilis.log"

maxBytes: int = 5 * 1024 * 1024  # 5 MB
backupCount: int = 4

logs_dirpath: str = os.path.join(_get_project_root(), LOGS_DIR)
log_filepath: str = os.path.join(logs_dirpath, LOG_FILE_FORMAT)


def config_logger() -> None:
    """
    Configures the root logger with a colored console handler and a rotating file handler.

    This function sets up logging to output to both the console (with color-coded levels)
    and a rotating file for persistent storage. Handlers are added only if none exist
    to prevent duplicates. The logger level is set to DEBUG for maximum verbosity.

    Handlers:
    - Console: Uses colorlog for level-specific colors, logs at DEBUG level.
    - File: Rotates files when they exceed maxBytes, keeps up to backupCount backups.

    Raises:
        Any exceptions from handler initialization (e.g., file permission issues).
    """
    logger: logging.Logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    # Suppress httpx and httpcore INFO logs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    file_format: logging.Formatter = logging.Formatter(
        "[ %(asctime)s ] %(name)s - %(levelname)s - [req=%(request_id)s] %(message)s"
    )
    console_format: colorlog.ColoredFormatter = colorlog.ColoredFormatter(
        "[ %(asctime)s ] %(name)s - %(log_color)s%(levelname)s%(reset)s - [req=%(request_id)s] %(message)s",
        datefmt=None,
        reset=True,
        log_colors={
            "DEBUG": "cyan",
            "INFO": "green",
            "WARNING": "yellow",
            "ERROR": "red",
            "CRITICAL": "bold_red",
        },
    )

    if not logger.handlers:
        req_filter = _RequestIdFilter()
        console_handler: logging.StreamHandler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(console_format)
        console_handler.addFilter(req_filter)
        logger.addHandler(console_handler)

        try:
            os.makedirs(logs_dirpath, exist_ok=True)
            file_handler: RotatingFileHandler = RotatingFileHandler(
                log_filepath,
                maxBytes=maxBytes,
                backupCount=backupCount,
                encoding="utf-8",
            )
            file_handler.setLevel(logging.INFO)
            file_handler.setFormatter(file_format)
            file_handler.addFilter(req_filter)
            logger.addHandler(file_handler)
        except OSError as e:
            logger.warning(f"File logging disabled ({logs_dirpath}): {e}")


config_logger()

__all__ = [
    "config_logger",
    "get_current_timestamp",
    "request_id_var",
    "sanitize_for_log",
]
