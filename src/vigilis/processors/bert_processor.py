import hashlib
import pickle
from pathlib import Path
from typing import Any

import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score

from vigilis.utils.config import load_yaml_config
from vigilis.utils.logger import logging, sanitize_for_log


class BertProcessor:
    """
    Handles log classification using a pre-trained BERT model.

    Responsibilities:
        - Load a pre-trained SentenceTransformer model and a classifier (pickled).
        - Generate embeddings for log messages.
        - Predict the category using the classifier and map it to a human-readable label.
        - Handle low-confidence predictions by returning 'Unclassified'.
    """

    def __init__(self) -> None:
        """
        Initializes the BertProcessor by loading the pre-trained model and classifier.
        """
        self.LABEL_MAP: dict[int, str] = {
            0: "Critical Error",
            1: "Error",
            2: "HTTP Status",
            3: "Resource Usage",
            4: "Security Alert",
        }
        bert_cfg: dict[str, Any] = load_yaml_config("params.yml").get("bert", {})
        self.model_name: str = str(bert_cfg.get("model_name", "all-MiniLM-L6-v2"))
        self.model_relpath: str = str(
            bert_cfg.get("model_path", "files/models/model.pkl")
        )
        self.confidence_threshold: float = float(
            bert_cfg.get("confidence_threshold", 0.5)
        )
        self.transformer: Any = None
        self.clf: Any = None
        self._load_models()

    def _load_models(self) -> None:
        """
        Loads the SentenceTransformer and the pickled classifier.

        Raises:
            FileNotFoundError: If the model pickle file does not exist.
            Exception: If loading the models fails.
        """
        try:
            project_root: Path = Path(__file__).resolve().parents[3]
            models_dir: Path = (project_root / "files" / "models").resolve()
            model_path: Path = (project_root / self.model_relpath).resolve()

            if not model_path.is_relative_to(models_dir):
                raise ValueError(f"Model path {model_path} must be inside {models_dir}")

            if not model_path.exists():
                logging.error(f"Model file not found at {model_path}")
                raise FileNotFoundError(f"Model file not found at {model_path}")

            self.transformer = SentenceTransformer(self.model_name)

            expected_sha256 = (
                "5fa8f293fe5ec4110eaae39337649c6c27e11c581546f8634dc8d3ccfb7a2f5a"
            )
            with open(model_path, "rb") as f:
                model_bytes = f.read()
                if isinstance(model_bytes, (bytes, bytearray)):
                    actual_sha256 = hashlib.sha256(model_bytes).hexdigest()
                    if actual_sha256 != expected_sha256:
                        raise ValueError(
                            f"Model integrity check failed for {model_path}: "
                            f"expected {expected_sha256}, got {actual_sha256}"
                        )
                    f.seek(0)
                self.clf = pickle.load(f)

        except Exception as e:
            logging.error(
                f"Failed to load BERT models: {sanitize_for_log(e)}", exc_info=True
            )
            raise

    def _label_from_proba_row(self, row: Any) -> str:
        """Map a single class-probability row to a label using the confidence gate."""
        if row.max() < self.confidence_threshold:
            return "Unclassified"
        best_pos: int = int(row.argmax())
        classes = getattr(self.clf, "classes_", None)
        label_index: int = int(classes[best_pos]) if classes is not None else best_pos
        return self.LABEL_MAP.get(label_index, "Unclassified")

    def classify(self, message: str) -> str:
        """
        Analyzes a log message using a BERT-based classifier to determine its category.

        Args:
            message (str): The log message string to analyze.

        Returns:
            str: The category label if a match is found with high confidence, otherwise "Unclassified".
        """
        try:
            if not self.transformer or not self.clf:
                return "Unclassified"

            embeddings = self.transformer.encode([message], show_progress_bar=False)
            proba: Any = self.clf.predict_proba(embeddings)
            return self._label_from_proba_row(proba[0])

        except Exception as e:
            logging.error(
                f"Error in BertProcessor: {sanitize_for_log(e)}", exc_info=True
            )
            return "Unclassified"

    def classify_batch(self, messages: list[str]) -> list[str]:
        """
        Classifies a batch of log messages in a single vectorized embedding and scoring pass.

        Args:
            messages (list[str]): Log message strings to classify.

        Returns:
            list[str]: Category labels aligned with input messages.
        """
        if not messages:
            return []
        if not self.transformer or not self.clf:
            return ["Unclassified"] * len(messages)

        try:
            embeddings = self.transformer.encode(messages, show_progress_bar=False)
            proba: Any = self.clf.predict_proba(embeddings)
            return [self._label_from_proba_row(row) for row in proba]
        except Exception as e:
            logging.error(
                f"Error in BertProcessor batch: {sanitize_for_log(e)}", exc_info=True
            )
            return ["Unclassified"] * len(messages)


def main() -> None:
    """
    Main function to test the BertProcessor class with sample logs.
    """
    processor: BertProcessor = BertProcessor()

    df = pd.read_csv("files/dataset/syn_logs_5k.csv")
    bert_df = df[df["complexity"] == "bert"]

    y_hat = bert_df["log_message"].apply(processor.classify)
    y_test = bert_df["target_label"]

    logging.info(f"BERT Accuracy: {accuracy_score(y_test, y_hat) * 100:.2f}%")


if __name__ == "__main__":
    main()

__all__ = ["BertProcessor", "main"]
