"""Pytest configuration and shared test isolation."""

import logging
import os

os.environ["GOOGLE_API_KEY"] = "goofy-ahh-google-key"
os.environ["LANGCHAIN_API_KEY"] = "goofy-ahh-langchain-key"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"

# Pre-populate the root logger before importing vigilis.utils.logger so
# config_logger() sees an existing handler and skips creating logs/ files.
_root_logger = logging.getLogger()
if not _root_logger.handlers:
    _root_logger.addHandler(logging.NullHandler())
