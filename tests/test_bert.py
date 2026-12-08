import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from vigilis.processors.bert_processor import BertProcessor


class TestBertProcessor(unittest.TestCase):
    @patch("vigilis.processors.bert_processor.SentenceTransformer")
    @patch("vigilis.processors.bert_processor.pickle.load")
    @patch("vigilis.processors.bert_processor.open")
    @patch("vigilis.processors.bert_processor.Path.exists")
    def setUp(self, mock_exists, mock_open, mock_pickle_load, mock_transformer_cls):
        mock_exists.return_value = True

        self.mock_clf = MagicMock()
        mock_pickle_load.return_value = self.mock_clf

        self.mock_transformer = MagicMock()
        mock_transformer_cls.return_value = self.mock_transformer

        self.processor = BertProcessor()

    def test_classify_high_confidence(self):
        self.mock_transformer.encode.return_value = np.array([[0.1, 0.2]])

        self.mock_clf.predict_proba.return_value = np.array(
            [[0.02, 0.03, 0.02, 0.03, 0.9]]
        )
        self.mock_clf.classes_ = [0, 1, 2, 3, 4]

        label = self.processor.classify("System security breach")

        self.assertEqual(label, "Security Alert")
        self.mock_transformer.encode.assert_called()
        self.mock_clf.predict_proba.assert_called()

    def test_classify_low_confidence(self):
        self.mock_transformer.encode.return_value = np.array([[0.1, 0.2]])
        self.mock_clf.predict_proba.return_value = np.array([[0.4, 0.3, 0.2, 0.1]])

        label = self.processor.classify("Ambiguous message")
        self.assertEqual(label, "Unclassified")

    def test_classify_batch_mixed_confidence(self):
        self.mock_transformer.encode.return_value = np.array([[0.1, 0.2], [0.3, 0.4]])
        self.mock_clf.predict_proba.return_value = np.array(
            [
                [0.9, 0.05, 0.02, 0.02, 0.01],
                [0.3, 0.25, 0.2, 0.15, 0.1],
            ]
        )
        self.mock_clf.classes_ = [0, 1, 2, 3, 4]

        labels = self.processor.classify_batch(["Crash", "Ambiguous"])
        self.assertEqual(labels, ["Critical Error", "Unclassified"])

    def test_classify_not_initialized(self):
        self.processor.transformer = None
        self.processor.clf = None

        label = self.processor.classify("msg")
        self.assertEqual(label, "Unclassified")

    @patch("vigilis.processors.bert_processor.logging")
    def test_classify_error(self, mock_logging):
        self.mock_transformer.encode.side_effect = Exception("Encode Error")

        label = self.processor.classify("msg")
        self.assertEqual(label, "Unclassified")

    def test_classify_batch_empty_and_threshold_boundary(self):
        self.assertEqual(self.processor.classify_batch([]), [])
        self.mock_transformer.encode.return_value = [[0.1, 0.2]]
        self.mock_clf.predict_proba.return_value = np.array([[0.5, 0.2, 0.1, 0.1, 0.1]])
        self.mock_clf.classes_ = [0, 1, 2, 3, 4]
        self.assertEqual(self.processor.classify_batch(["Edge"]), ["Critical Error"])

    @patch("vigilis.processors.bert_processor.SentenceTransformer")
    def test_load_models_rejects_outside_models_dir(self, mock_st):
        from vigilis.processors.bert_processor import BertProcessor

        with patch(
            "vigilis.processors.bert_processor.load_yaml_config",
            return_value={"bert": {"model_path": "../../etc/passwd"}},
        ):
            with self.assertRaises(ValueError):
                BertProcessor()


if __name__ == "__main__":
    unittest.main()
