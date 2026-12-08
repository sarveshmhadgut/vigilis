from pathlib import Path

import pandas as pd

from vigilis.processors.bert_processor import BertProcessor
from vigilis.processors.llm_processor import LlmProcessor
from vigilis.processors.regex_processor import RegexProcessor
from vigilis.utils.logger import logging


class LogClassifier:
    """
    Orchestrates the log classification process using a tiered fallback pipeline.

    Responsibilities:
        - Initialize specific processors (Regex, BERT, LLM).
        - Implement a tiered classification strategy:
            1. Try Regex matching for known deterministic patterns.
            2. Fall back to BERT classification for semantic understanding.
            3. Escalate low-confidence ("Unclassified") logs to the LLM tier.
        - Process batches of logs from CSV files.
        - Generate and save labelled datasets.
    """

    def __init__(self) -> None:
        """
        Initializes the LogClassifier by instantiating the specific processors.
        """
        self.regex_processor: RegexProcessor = RegexProcessor()
        self.bert_processor: BertProcessor = BertProcessor()
        self.llm_processor: LlmProcessor = LlmProcessor()

    def classify_message(self, src: str, message: str) -> str:
        """
        Classifies a single log message based on its source and content.

        Args:
            src (str): The source system of the log.
            message (str): The log message content.

        Returns:
            str: The determined classification label.
        """
        label = self.regex_processor.classify(message=message)
        if label:
            return label

        label = self.bert_processor.classify(message=message)
        if label != "Unclassified":
            return label

        logging.debug(f"Escalating log from source={src!r} to LLM tier")
        return self.llm_processor.classify(message=message)

    def batch_classify(self, logs: list[dict[str, str]]) -> list[str]:
        """
        Classifies a batch of log messages using tiered batch escalation.

        Args:
            logs (list[dict[str, str]]): A list of dictionaries containing 'source' and 'log_message'.

        Returns:
            list[str]: A list of classification labels corresponding to the input logs.
        """
        if not logs:
            return []

        results: list[str] = ["Unclassified"] * len(logs)
        bert_indices: list[int] = []
        bert_messages: list[str] = []

        for idx, log in enumerate(logs):
            message = log["log_message"]
            regex_label = self.regex_processor.classify(message=message)
            if regex_label:
                results[idx] = regex_label
            else:
                bert_indices.append(idx)
                bert_messages.append(message)

        if not bert_messages:
            return results

        bert_labels = self.bert_processor.classify_batch(bert_messages)
        llm_indices: list[int] = []
        llm_messages: list[str] = []

        for idx, bert_label, message in zip(bert_indices, bert_labels, bert_messages):
            if bert_label != "Unclassified":
                results[idx] = bert_label
            else:
                llm_indices.append(idx)
                llm_messages.append(message)

        if llm_messages:
            llm_labels = self.llm_processor.classify_batch(llm_messages)
            for idx, llm_label in zip(llm_indices, llm_labels):
                results[idx] = llm_label

        return results

    def generate_labelled_logs(
        self,
        logs_dirpath: str,
        output_path: str = "./files/artifacts/labelled_logs.csv",
    ) -> None:
        """
        Reads logs from a CSV, classifies them, and saves the results.

        Args:
            logs_dirpath (str): Path to the input CSV file.
            output_path (str): Path to save the labelled CSV file.

        Raises:
            FileNotFoundError: If the input CSV file is not found.
            Exception: If an error occurs during processing or saving.
        """
        df: pd.DataFrame = pd.read_csv(logs_dirpath, dtype=str, keep_default_na=False)

        logs: list[dict[str, str]] = [
            {str(k): str(v) for k, v in row.items()}
            for row in df[["source", "log_message"]].to_dict("records")
        ]
        df["label"] = self.batch_classify(logs)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)


def main() -> None:
    """
    Entry point for the log classification application.

    Instantiates the LogClassifier and triggers the generation of labelled logs
    from the test dataset.
    """
    classifier: LogClassifier = LogClassifier()
    classifier.generate_labelled_logs("./files/dataset/test_logs.csv")


if __name__ == "__main__":
    main()

__all__ = ["LogClassifier", "main"]
