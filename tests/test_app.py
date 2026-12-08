import io
import os
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from vigilis.app.app import _RATE_LIMIT_BUCKETS, app, classifier


class TestApp(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        _RATE_LIMIT_BUCKETS.clear()
        self._patch_single = patch.object(
            classifier, "classify_message", return_value="User Action"
        )
        self._patch_batch = patch.object(
            classifier, "batch_classify", return_value=["User Action"]
        )
        self.mock_classify = self._patch_single.start()
        self.mock_batch = self._patch_batch.start()

    def tearDown(self):
        self._patch_single.stop()
        self._patch_batch.stop()
        _RATE_LIMIT_BUCKETS.clear()

    def test_home_page(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Vigilis", response.text)
        self.assertIn("gemini-halftone-canvas", response.text)
        self.assertIn("header-blur", response.text)
        self.assertNotIn("style=", response.text)
        csp = response.headers.get("Content-Security-Policy", "")
        self.assertIn("script-src 'self' 'nonce-", csp)
        self.assertIn("style-src 'self'", csp)
        self.assertIn("object-src 'none'", csp)
        self.assertIn("frame-ancestors 'none'", csp)
        self.assertEqual(response.headers.get("X-Content-Type-Options"), "nosniff")

    def test_classify_api(self):
        payload = {"source": "TestSrc", "log_message": "Test Message"}
        response = self.client.post("/classify", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["label"], "User Action")
        self.assertEqual(data["source"], "TestSrc")

        v1_response = self.client.post("/api/v1/classify", json=payload)
        self.assertEqual(v1_response.status_code, 200)
        self.assertEqual(v1_response.json()["label"], "User Action")

    def test_classify_batch_api(self):
        payload = {
            "logs": [
                {"source": "S1", "log_message": "M1"},
                {"source": "S2", "log_message": "M2"},
            ]
        }
        classifier.batch_classify.return_value = ["User Action", "System Notification"]

        response = self.client.post("/classify/batch", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(len(data["results"]), 2)
        self.assertEqual(data["results"][0]["label"], "User Action")

    def test_predict_upload_success(self):
        # Create a dummy CSV file in memory
        csv_content = (
            "source,log_message\nCRM,Error connecting to DB\nFirewall,Block IP"
        )
        files = {"file": ("test.csv", io.BytesIO(csv_content.encode()), "text/csv")}

        classifier.batch_classify.return_value = ["Critical Error", "Security Alert"]

        response = self.client.post("/predict", files=files)
        self.assertEqual(response.status_code, 200)
        self.assertIn("test.csv", response.text)
        self.assertIn("Critical Error", response.text)
        self.assertIn("metric-card", response.text)
        self.assertIn('href="/"', response.text)
        self.assertIn("Reset", response.text)

    def test_predict_upload_missing_columns(self):
        csv_content = "wrong_col,data\n1,2"
        files = {"file": ("bad.csv", io.BytesIO(csv_content.encode()), "text/csv")}

        response = self.client.post("/predict", files=files)
        self.assertEqual(response.status_code, 200)
        self.assertIn(
            "CSV must contain &#39;source&#39; and &#39;log_message&#39; columns",
            response.text,
        )

    def test_predict_upload_exceeds_size_limit(self):
        with (
            patch("vigilis.app.app.MAX_CSV_BYTES", 32),
            patch("vigilis.app.app._MAX_CSV_MB", "0.00003"),
        ):
            oversized = b"source,log_message\n" + (b"a,b\n" * 20)
            files = {"file": ("large.csv", io.BytesIO(oversized), "text/csv")}

            response = self.client.post("/predict", files=files)
            self.assertEqual(response.status_code, 200)
            self.assertIn("exceeds the", response.text)

    def test_metrics_endpoint(self):
        response = self.client.get("/metrics")
        self.assertEqual(response.status_code, 200)
        self.assertIn("app_memory_usage_bytes", response.text)
        self.assertIn("app_input_length_chars", response.text)

    def test_healthz_endpoint(self):
        response = self.client.get("/healthz")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_predict_csv_formula_neutralization(self):
        import base64
        import re

        csv_content = "source,log_message\n=CMD(),+malicious_payload"
        files = {"file": ("formula.csv", io.BytesIO(csv_content.encode()), "text/csv")}
        classifier.batch_classify.return_value = ["-Alert"]

        response = self.client.post("/predict", files=files)
        self.assertEqual(response.status_code, 200)

        match = re.search(r"data:text/csv;base64,([A-Za-z0-9+/=]+)", response.text)
        self.assertIsNotNone(match)
        assert match is not None
        decoded = base64.b64decode(match.group(1)).decode("utf-8")
        self.assertIn("'=CMD()", decoded)
        self.assertIn("'+malicious_payload", decoded)
        self.assertIn("'-Alert", decoded)

    def test_predict_download_filename_includes_timestamp(self):
        csv_content = "source,log_message\nsys,Started"
        files = {"file": ("test.csv", io.BytesIO(csv_content.encode()), "text/csv")}
        classifier.batch_classify.return_value = ["System Notification"]

        response = self.client.post("/predict", files=files)
        self.assertEqual(response.status_code, 200)
        self.assertRegex(
            response.text,
            r'download="labelled_logs_\d{8}_\d{6}\.csv"',
        )

    def test_predict_empty_and_nan_cells_coerced_to_str(self):
        csv_content = "source,log_message\n,Started\nsys,\n"
        files = {"file": ("nan.csv", io.BytesIO(csv_content.encode()), "text/csv")}
        classifier.batch_classify.return_value = ["System Notification", "Unclassified"]

        response = self.client.post("/predict", files=files)
        self.assertEqual(response.status_code, 200)
        called_logs = classifier.batch_classify.call_args[0][0]
        self.assertEqual(
            called_logs,
            [
                {"source": "", "log_message": "Started"},
                {"source": "sys", "log_message": ""},
            ],
        )

    def test_predict_csv_formula_neutralization_extra_col_and_whitespace(self):
        import base64
        import re

        csv_content = "source,log_message,extra\nsys, =CMD(),@evil"
        files = {"file": ("extra.csv", io.BytesIO(csv_content.encode()), "text/csv")}
        classifier.batch_classify.return_value = ["User Action"]

        response = self.client.post("/predict", files=files)
        self.assertEqual(response.status_code, 200)

        match = re.search(r"data:text/csv;base64,([A-Za-z0-9+/=]+)", response.text)
        self.assertIsNotNone(match)
        assert match is not None
        decoded = base64.b64decode(match.group(1)).decode("utf-8")
        self.assertIn("' =CMD()", decoded)
        self.assertIn("'@evil", decoded)

    def test_predict_invalid_utf8_upload(self):
        files = {"file": ("bad.csv", io.BytesIO(b"\xff\xfe\x00\x01"), "text/csv")}
        response = self.client.post("/predict", files=files)
        self.assertEqual(response.status_code, 200)
        self.assertIn("Uploaded CSV must be valid UTF-8 text.", response.text)

    def test_predict_empty_zero_row_csv(self):
        csv_content = "source,log_message\n"
        files = {"file": ("empty.csv", io.BytesIO(csv_content.encode()), "text/csv")}
        classifier.batch_classify.return_value = []

        response = self.client.post("/predict", files=files)
        self.assertEqual(response.status_code, 200)
        classifier.batch_classify.assert_called_once_with([])

    def test_predict_malformed_csv_syntax(self):
        csv_content = 'source,log_message\nsys,"unclosed quote\n'
        files = {
            "file": ("malformed.csv", io.BytesIO(csv_content.encode()), "text/csv")
        }

        response = self.client.post("/predict", files=files)
        self.assertEqual(response.status_code, 200)
        self.assertIn("Failed to process uploaded CSV file.", response.text)

    def test_classify_api_validation_and_error(self):
        invalid_resp = self.client.post(
            "/classify", json={"source": "", "log_message": "msg"}
        )
        self.assertEqual(invalid_resp.status_code, 422)

        classifier.classify_message.side_effect = RuntimeError("boom")
        err_resp = self.client.post(
            "/classify", json={"source": "S1", "log_message": "M1"}
        )
        self.assertEqual(err_resp.status_code, 500)
        self.assertEqual(err_resp.json()["detail"], "Internal classification error.")

    def test_classify_batch_api_error(self):
        classifier.batch_classify.side_effect = RuntimeError("boom")
        err_resp = self.client.post(
            "/classify/batch",
            json={"logs": [{"source": "S1", "log_message": "M1"}]},
        )
        self.assertEqual(err_resp.status_code, 500)
        self.assertEqual(err_resp.json()["detail"], "Internal classification error.")

    def test_security_headers_and_cache_control(self):
        resp = self.client.get("/healthz")
        self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(resp.headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(resp.headers.get("Referrer-Policy"), "no-referrer")

        classifier.classify_message.return_value = "User Action"
        api_resp = self.client.post(
            "/classify", json={"source": "S1", "log_message": "User U1 logged in."}
        )
        self.assertEqual(api_resp.headers.get("Cache-Control"), "no-store")

    def test_predict_upload_exceeds_max_rows(self):
        with unittest.mock.patch("vigilis.app.app.MAX_CSV_ROWS", 2):
            csv_bytes = b"source,log_message\nS1,M1\nS2,M2\nS3,M3\n"
            resp = self.client.post(
                "/predict",
                files={"file": ("many.csv", csv_bytes, "text/csv")},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertIn("CSV exceeds maximum allowed 2 rows.", resp.text)

    def test_classify_schema_422_bounds(self):
        resp_empty = self.client.post("/classify/batch", json={"logs": []})
        self.assertEqual(resp_empty.status_code, 422)

        resp_too_many = self.client.post(
            "/classify/batch",
            json={"logs": [{"source": "S1", "log_message": "M1"}] * 1001},
        )
        self.assertEqual(resp_too_many.status_code, 422)

        resp_long_src = self.client.post(
            "/classify", json={"source": "S" * 257, "log_message": "M1"}
        )
        self.assertEqual(resp_long_src.status_code, 422)

    def test_api_key_auth_and_fail_closed(self):
        payload = {"source": "S1", "log_message": "M1"}
        with patch.dict(os.environ, {"VIGILIS_API_KEY": "secret-key"}):
            self.assertEqual(self.client.get("/healthz").status_code, 200)
            self.assertEqual(
                self.client.post("/classify", json=payload).status_code, 401
            )
            self.assertEqual(
                self.client.post(
                    "/classify",
                    json=payload,
                    headers={"Authorization": "Bearer wrong"},
                ).status_code,
                401,
            )
            self.assertEqual(
                self.client.post(
                    "/classify",
                    json=payload,
                    headers={"Authorization": "Bearer secret-key"},
                ).status_code,
                200,
            )
            self.assertEqual(
                self.client.post(
                    "/classify",
                    json=payload,
                    headers={"X-API-Key": "secret-key"},
                ).status_code,
                200,
            )

        with patch.dict(
            os.environ, {"VIGILIS_API_KEY": "", "VIGILIS_REQUIRE_AUTH": "true"}
        ):
            self.assertEqual(
                self.client.post("/classify", json=payload).status_code, 401
            )

    def test_rate_limit_429(self):
        payload = {"source": "S1", "log_message": "M1"}
        with patch.dict(os.environ, {"VIGILIS_RATE_LIMIT_RPM": "2"}):
            self.assertEqual(
                self.client.post("/classify", json=payload).status_code, 200
            )
            self.assertEqual(
                self.client.post("/classify", json=payload).status_code, 200
            )
            resp = self.client.post("/classify", json=payload)
            self.assertEqual(resp.status_code, 429)
            self.assertIn("Rate limit exceeded", resp.json()["detail"])

    def test_readyz_and_lifespan(self):
        with patch.object(classifier, "_instance", None):
            self.assertEqual(self.client.get("/readyz").status_code, 503)

        mock_instance = MagicMock()
        with patch.object(classifier, "_instance", mock_instance):
            resp = self.client.get("/readyz")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json(), {"status": "ready"})

        with patch("vigilis.app.app.classifier.load") as mock_load:
            with TestClient(app) as lifespan_client:
                self.assertEqual(lifespan_client.get("/healthz").status_code, 200)
            mock_load.assert_called_once()


if __name__ == "__main__":
    unittest.main()
