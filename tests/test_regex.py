import unittest

from vigilis.processors.regex_processor import RegexProcessor


class TestRegexProcessor(unittest.TestCase):
    def setUp(self) -> None:
        self.processor = RegexProcessor()

    def test_user_action(self) -> None:
        self.assertEqual(
            self.processor.classify("User User42 logged in."), "User Action"
        )
        self.assertEqual(
            self.processor.classify("Account with ID 101 created by User5."),
            "User Action",
        )

    def test_system_notification(self) -> None:
        self.assertEqual(
            self.processor.classify("Backup completed successfully."),
            "System Notification",
        )
        self.assertEqual(
            self.processor.classify("System updated to version 2.1.0."),
            "System Notification",
        )

    def test_security_alert(self) -> None:
        self.assertEqual(
            self.processor.classify("Unauthorized access attempt detected"),
            "Security Alert",
        )

    def test_unmatched_returns_none(self) -> None:
        self.assertIsNone(
            self.processor.classify("Completely unknown unstructured error")
        )


if __name__ == "__main__":
    unittest.main()
