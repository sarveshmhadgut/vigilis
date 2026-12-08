import logging
import unittest

from vigilis.utils.logger import config_logger, get_current_timestamp


class TestLogger(unittest.TestCase):
    def test_get_current_timestamp_format(self) -> None:
        ts = get_current_timestamp()
        self.assertRegex(ts, r"^\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}$")

    def test_config_logger_is_idempotent(self) -> None:
        root = logging.getLogger()
        before = len(root.handlers)
        config_logger()
        self.assertEqual(len(root.handlers), before)


if __name__ == "__main__":
    unittest.main()
