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

    def test_remaining_regex_rules(self) -> None:
        cases = [
            ("User User42 logged out.", "User Action"),
            ("User login successful.", "User Action"),
            ("Backup started at 2026-01-01 01:00:00.", "System Notification"),
            ("Backup ended at 2026-01-01 02:00:00.", "System Notification"),
            (
                "File report.csv uploaded successfully by user User1.",
                "System Notification",
            ),
            ("Disk cleanup completed successfully.", "System Notification"),
            ("System reboot initiated by user User1.", "System Notification"),
            ("Failed login from 10.0.0.1", "Security Alert"),
            ("IP address blocked due to abuse", "Security Alert"),
            ("Suspicious activity detected", "Security Alert"),
        ]
        for msg, expected in cases:
            self.assertEqual(self.processor.classify(msg), expected)


if __name__ == "__main__":
    unittest.main()
