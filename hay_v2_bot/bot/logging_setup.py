from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler

from hay_v2_bot.config import Settings
from hay_v2_bot.logging_utils import (
    attach_redaction,
    configure_third_party_loggers,
    log_level,
)

LOG_MAX_BYTES = 5 * 1024 * 1024
LOG_BACKUP_COUNT = 3
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s [%(filename)s:%(lineno)d]: %(message)s"


def setup_logging(settings: Settings) -> logging.Logger:
    log = logging.getLogger("hay_v2_bot")
    level = log_level()
    log.setLevel(level)
    log.propagate = False
    formatter = logging.Formatter(LOG_FORMAT)

    if not any(getattr(handler, "_app_console", False) for handler in log.handlers):
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler._app_console = True
        stream_handler.setFormatter(formatter)
        attach_redaction(stream_handler)
        log.addHandler(stream_handler)

    if not any(getattr(handler, "_app_file", False) for handler in log.handlers):
        log_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bot.log")
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=LOG_MAX_BYTES,
            backupCount=LOG_BACKUP_COUNT,
            encoding="utf-8",
        )
        file_handler._app_file = True
        file_handler.setFormatter(formatter)
        attach_redaction(file_handler)
        log.addHandler(file_handler)

    root = logging.getLogger()
    root.setLevel(level)
    if not any(getattr(handler, "_app_root_console", False) for handler in root.handlers):
        root_handler = logging.StreamHandler(sys.stdout)
        root_handler._app_root_console = True
        root_handler.setFormatter(formatter)
        attach_redaction(root_handler)
        root.addHandler(root_handler)

    configure_third_party_loggers()
    return log
