import re
from re import Pattern

import pandas as pd
from sklearn.metrics import accuracy_score

from vigilis.utils.logger import logging


class RegexProcessor:
    """
    Handles log classification using regular expression matching.

    Responsibilities:
        - Maintain a prioritized list of regex patterns mapped to classification labels.
        - Iterate through rules to find the first matching pattern for a given log message.
        - Return 'User Action', 'System Notification', or 'Security Alert' based on matches.
    """

    def __init__(self) -> None:
        """
        Initializes the RegexProcessor with a list of compiled regex rules.
        """
        self.REGEX_RULES: list[tuple[Pattern[str], str]] = [
            (
                re.compile(r"^User User\d+ logged (in|out)\.$"),
                "User Action",
            ),
            (
                re.compile(r"^Account with ID \d+ created by User\d+\.$"),
                "User Action",
            ),
            (
                re.compile(
                    r"^Backup started at \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.$"
                ),
                "System Notification",
            ),
            (
                re.compile(r"^Backup ended at \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.$"),
                "System Notification",
            ),
            (
                re.compile(r"^Backup completed successfully\.$"),
                "System Notification",
            ),
            (
                re.compile(r"^System updated to version \d+\.\d+\.\d+\.$"),
                "System Notification",
            ),
            (
                re.compile(r"^File .+ uploaded successfully by user User\d+\.$"),
                "System Notification",
            ),
            (
                re.compile(r"^Disk cleanup completed successfully\.$"),
                "System Notification",
            ),
            (
                re.compile(r"^System reboot initiated by user User\d+\.$"),
                "System Notification",
            ),
            (
                re.compile(r"^User login successful\.$", re.IGNORECASE),
                "User Action",
            ),
            (
                re.compile(
                    r"\bunauthorized\b|\bfailed login\b|\bblocked\b|\bsuspicious\b",
                    re.IGNORECASE,
                ),
                "Security Alert",
            ),
        ]

    def classify(self, message: str) -> str | None:
        """
        Analyzes a log message using regular expressions to determine its category.

        Args:
            message (str): The log message string to analyze.

        Returns:
            str | None: The category label if a match is found, otherwise None.

        Raises:
            Exception: Captures and logs any unexpected errors during processing.
        """
        try:
            for pattern, label in self.REGEX_RULES:
                if pattern.search(message):
                    return label

            return None

        except Exception as e:
            logging.error(f"Error in RegexProcessor: {e}", exc_info=True)
            return None


def main() -> None:
    """
    Main function to test the RegexProcessor class with sample logs.
    """
    processor: RegexProcessor = RegexProcessor()

    df = pd.read_csv("files/dataset/syn_logs_5k.csv")
    regex_df = df[df["complexity"] == "regex"]

    y_hat = regex_df["log_message"].apply(processor.classify).fillna("Unclassified")
    y_test = regex_df["target_label"]

    logging.info(f"Regex Accuracy: {accuracy_score(y_test, y_hat) * 100:.2f}%")


if __name__ == "__main__":
    main()

__all__ = ["RegexProcessor", "main"]
