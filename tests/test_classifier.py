import unittest
from unittest.mock import MagicMock, patch

from vigilis.classifier import LogClassifier


class TestLogClassifier(unittest.TestCase):
    @patch("vigilis.classifier.LlmProcessor")
    @patch("vigilis.classifier.BertProcessor")
    @patch("vigilis.classifier.RegexProcessor")
    def setUp(
        self,
        mock_regex_cls: MagicMock,
        mock_bert_cls: MagicMock,
        mock_llm_cls: MagicMock,
    ) -> None:
        self.mock_regex = mock_regex_cls.return_value
        self.mock_bert = mock_bert_cls.return_value
        self.mock_llm = mock_llm_cls.return_value
        self.classifier = LogClassifier()

    def test_tier1_regex_short_circuits(self) -> None:
        self.mock_regex.classify.return_value = "User Action"

        label = self.classifier.classify_message("auth", "User User1 logged in.")

        self.assertEqual(label, "User Action")
        self.mock_bert.classify.assert_not_called()
        self.mock_llm.classify.assert_not_called()

    def test_tier2_bert_handles_regex_miss(self) -> None:
        self.mock_regex.classify.return_value = None
        self.mock_bert.classify.return_value = "Critical Error"

        label = self.classifier.classify_message("db", "Connection pool exhausted")

        self.assertEqual(label, "Critical Error")
        self.mock_llm.classify.assert_not_called()

    def test_tier3_llm_handles_unclassified(self) -> None:
        self.mock_regex.classify.return_value = None
        self.mock_bert.classify.return_value = "Unclassified"
        self.mock_llm.classify.return_value = "Workflow Error"

        label = self.classifier.classify_message("crm", "Escalation rule failed")

        self.assertEqual(label, "Workflow Error")
        self.mock_llm.classify.assert_called_once_with(message="Escalation rule failed")

    def test_batch_classify_preserves_order_and_cascades(self) -> None:
        self.mock_regex.classify.side_effect = ["User Action", None, None]
        self.mock_bert.classify_batch.return_value = ["Critical Error", "Unclassified"]
        self.mock_llm.classify_batch.return_value = ["Workflow Error"]

        logs = [
            {"source": "auth", "log_message": "User User1 logged in."},
            {"source": "db", "log_message": "Connection pool exhausted"},
            {"source": "crm", "log_message": "Escalation rule failed"},
        ]

        labels = self.classifier.batch_classify(logs)

        self.assertEqual(labels, ["User Action", "Critical Error", "Workflow Error"])
        self.mock_bert.classify_batch.assert_called_once_with(
            ["Connection pool exhausted", "Escalation rule failed"]
        )
        self.mock_llm.classify_batch.assert_called_once_with(["Escalation rule failed"])

    def test_generate_labelled_logs_coerces_empty_cells(self) -> None:
        import tempfile
        from pathlib import Path

        self.mock_regex.classify.return_value = "User Action"
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = Path(tmpdir) / "in.csv"
            out_path = Path(tmpdir) / "out.csv"
            in_path.write_text(
                "source,log_message\n,User User1 logged in.\n", encoding="utf-8"
            )

            self.classifier.generate_labelled_logs(str(in_path), str(out_path))

            self.mock_regex.classify.assert_called_once_with(
                message="User User1 logged in."
            )
            self.assertTrue(out_path.exists())


if __name__ == "__main__":
    unittest.main()
