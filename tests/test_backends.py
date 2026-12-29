from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from object_completeness.backends import ModelConfig, OpenAICompatibleClient, load_model_clients


class _Handler(BaseHTTPRequestHandler):
    requests = []

    def do_POST(self):  # noqa: N802
        body = self.rfile.read(int(self.headers["Content-Length"]))
        type(self).requests.append({"path": self.path, "headers": dict(self.headers), "body": json.loads(body)})
        payload = json.dumps({
            "id": "local-test-response",
            "model": self.path,
            "choices": [{"message": {"role": "assistant", "content": "{\"ok\": true}"}}],
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format, *args):  # noqa: A002
        return


class TestOpenAICompatibleClient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def setUp(self):
        _Handler.requests.clear()

    def test_url_normalization(self):
        for base, suffix in [
            (self.base_url, "/v1/chat/completions"),
            (self.base_url + "/v1", "/v1/chat/completions"),
            (self.base_url + "/v1/chat/completions", "/v1/chat/completions"),
        ]:
            self.assertEqual(ModelConfig(base, "m").chat_completions_url, self.base_url + suffix)

    def test_text_chat_and_authorization(self):
        client = OpenAICompatibleClient(ModelConfig(self.base_url + "/v1", "text-model", api_key="secret"))
        response = client.chat_text("Return JSON", temperature=0.0, max_tokens=20, seed=7)
        self.assertEqual(response.text, '{"ok": true}')
        request = _Handler.requests[-1]
        self.assertEqual(request["path"], "/v1/chat/completions")
        self.assertEqual(request["headers"]["Authorization"], "Bearer secret")
        self.assertEqual(request["body"]["model"], "text-model")
        self.assertEqual(request["body"]["seed"], 7)
        self.assertNotIn("secret", json.dumps(client.public_description()))

    def test_image_chat_uses_common_message_schema(self):
        client = OpenAICompatibleClient(ModelConfig(self.base_url, "vision-model"))
        response = client.chat_with_image("Inspect continuity", b"fake-png-bytes", max_tokens=30)
        self.assertEqual(response.response_id, "local-test-response")
        content = _Handler.requests[-1]["body"]["messages"][0]["content"]
        self.assertEqual(content[0]["type"], "text")
        self.assertEqual(content[1]["type"], "image_url")
        self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertNotIn("Authorization", _Handler.requests[-1]["headers"])

    def test_environment_and_file_configuration(self):
        with patch.dict("os.environ", {"TEST_BASE_URL": self.base_url, "TEST_MODEL": "env-model", "TEST_API_KEY": "x"}):
            cfg = ModelConfig.from_env("test")
            self.assertEqual(cfg.model, "env-model")
            self.assertEqual(cfg.api_key, "x")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "models.json"
            path.write_text(json.dumps({
                "llm": {"base_url": self.base_url, "model": "text"},
                "vlm": {"base_url": self.base_url + "/v1", "model": "vision"},
            }), encoding="utf-8")
            clients = load_model_clients(path)
            self.assertEqual(set(clients), {"llm", "vlm"})
            self.assertEqual(clients["vlm"].config.model, "vision")


if __name__ == "__main__":
    unittest.main()
