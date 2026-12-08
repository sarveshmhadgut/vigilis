import unittest
from unittest.mock import patch

import yaml

from vigilis.utils.config import load_yaml_config


class TestConfig(unittest.TestCase):
    def test_load_yaml_config_missing_file_returns_empty(self) -> None:
        self.assertEqual(load_yaml_config("nonexistent_config_xyz.yml"), {})

    def test_load_yaml_config_invalid_yaml_returns_empty(self) -> None:
        with patch(
            "vigilis.utils.config.yaml.safe_load",
            side_effect=yaml.YAMLError("bad yaml"),
        ):
            self.assertEqual(load_yaml_config("params.yml"), {})


if __name__ == "__main__":
    unittest.main()
