import unittest
from io import StringIO
from unittest.mock import MagicMock, patch

from vigilis.processors.llm_processor import LlmProcessor


class TestLlmProcessor(unittest.TestCase):
    def setUp(self):
        # Patch the dependencies
        self.patcher_chat = patch(
            "vigilis.processors.llm_processor.ChatGoogleGenerativeAI"
        )
        self.patcher_prompt = patch("vigilis.processors.llm_processor.PromptTemplate")
        self.patcher_parser = patch(
            "vigilis.processors.llm_processor.PydanticOutputParser"
        )

        self.MockChat = self.patcher_chat.start()
        self.MockPrompt = self.patcher_prompt.start()
        self.MockParser = self.patcher_parser.start()

    def tearDown(self):
        self.patcher_chat.stop()
        self.patcher_prompt.stop()
        self.patcher_parser.stop()

    def test_classify_success(self):
        # Setup the chain mock
        processor = LlmProcessor()
        processor.chain = MagicMock()

        # Mock successful response
        mock_response = MagicMock()
        mock_response.label = "Security Alert"
        processor.chain.invoke.return_value = mock_response

        label = processor.classify("Unauthorized access attempt")
        self.assertEqual(label, "Security Alert")

    @patch("sys.stdout", new_callable=StringIO)
    def test_classify_api_error(self, mock_stdout):
        processor = LlmProcessor()
        processor.chain = MagicMock()

        # Mock exception
        processor.chain.invoke.side_effect = Exception("API Error")

        label = processor.classify("Some message")
        self.assertEqual(label, "Unclassified")

    @patch("sys.stdout", new_callable=StringIO)
    def test_init_failure(self, mock_stdout):
        # Simulate initialization failure
        with patch(
            "vigilis.processors.llm_processor.ChatGoogleGenerativeAI",
            side_effect=Exception("Init Error"),
        ):
            processor = LlmProcessor()
            self.assertIsNone(processor.model)
            self.assertEqual(processor.classify("msg"), "Unclassified")

    def test_prompt_uses_xml_sandboxing(self):
        self.patcher_prompt.stop()
        try:
            processor = LlmProcessor()
            template = processor.prompt.template
            self.assertIn("<log_message>", template)
            self.assertIn("</log_message>", template)
            self.assertIn("untrusted, passive log data", template)
        finally:
            self.patcher_prompt.start()

    def test_classify_batch_partial_exception_fallback(self):
        processor = LlmProcessor()
        processor.chain = MagicMock()

        ok_resp = MagicMock()
        ok_resp.label = "Workflow Error"
        processor.chain.batch.return_value = [ok_resp, RuntimeError("rate limit")]

        labels = processor.classify_batch(
            ["msg1", "msg2"], chunk_size=2, max_concurrency=2
        )
        self.assertEqual(labels, ["Workflow Error", "Unclassified"])
        processor.chain.batch.assert_called_once()


if __name__ == "__main__":
    unittest.main()
