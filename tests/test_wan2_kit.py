import http.server
import json
import os
import tempfile
import threading
import unittest

import vram_preflight
import wan2_api_client


class TestVramPreflight(unittest.TestCase):
    def test_tiled_vae_saves_vram_at_720p(self):
        tiled = vram_preflight.estimate_vram(
            model_key="wan2.1-14b", precision="fp8", width=1280, height=720, frames=81, tiled_vae=True
        )
        untiled = vram_preflight.estimate_vram(
            model_key="wan2.1-14b", precision="fp8", width=1280, height=720, frames=81, tiled_vae=False
        )
        self.assertLess(tiled.peak_vram_gb, untiled.peak_vram_gb)
        self.assertGreater(tiled.tiled_vae_savings_gb, 0.0)
        self.assertTrue(any("VAEDecodeTiled" in w or "--tiled-vae" in w for w in untiled.warnings))

    def test_4k_plus_1_frame_warning(self):
        res = vram_preflight.estimate_vram(model_key="wan2.1-1.3b", frames=50)
        self.assertTrue(any("4k+1" in w for w in res.warnings))

    def test_cli_exit_code_on_insufficient_vram(self):
        code = vram_preflight.main(
            ["--model", "wan2.1-14b", "--precision", "fp16", "--width", "1280", "--height", "720", "--available-vram-gb", "16"]
        )
        self.assertEqual(code, 2)

    def test_cli_exit_code_on_sufficient_vram(self):
        code = vram_preflight.main(
            ["--model", "wan2.1-1.3b", "--precision", "fp8", "--width", "832", "--height", "480", "--available-vram-gb", "24"]
        )
        self.assertEqual(code, 0)


class TestWanApiClient(unittest.TestCase):
    def test_build_and_validate_workflow(self):
        wf = wan2_api_client.build_wan_workflow(
            prompt="Ocean waves crashing against basalt cliffs",
            model_preset="wan2.1-14b",
            width=832,
            height=480,
            frames=81,
            tiled_vae=True,
        )
        self.assertEqual(wan2_api_client.validate_workflow_graph(wf), [])
        self.assertEqual(wf["8"]["class_type"], "VAEDecodeTiled")

    def test_invalid_frame_count_rejected(self):
        with self.assertRaises(ValueError):
            wan2_api_client.build_wan_workflow(prompt="test", frames=50)

    def test_mock_submit_poll_and_download(self):
        fake_bytes = b"WEBM_FAKE_PAYLOAD"

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                assert "prompt" in body
                resp = json.dumps({"prompt_id": "job-123"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(resp)

            def do_GET(self):
                if self.path == "/history/job-123":
                    payload = {
                        "job-123": {
                            "status": {"status_str": "success"},
                            "outputs": {
                                "9": {
                                    "videos": [
                                        {"filename": "wan2_0001.webm", "subfolder": "", "type": "output"}
                                    ]
                                }
                            },
                        }
                    }
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps(payload).encode("utf-8"))
                elif self.path.startswith("/view?"):
                    self.send_response(200)
                    self.send_header("Content-Type", "video/webm")
                    self.end_headers()
                    self.wfile.write(fake_bytes)
                else:
                    self.send_response(404)
                    self.end_headers()

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{port}"
            wf = wan2_api_client.build_wan_workflow(prompt="test clip")
            pid = wan2_api_client.submit_prompt(url, wf)
            self.assertEqual(pid, "job-123")
            with tempfile.TemporaryDirectory() as td:
                saved = wan2_api_client.wait_and_download(url, pid, td, poll_interval=0.05, timeout_seconds=5.0)
                self.assertEqual(len(saved), 1)
                self.assertEqual(os.path.basename(saved[0]), "wan2_0001.webm")
                with open(saved[0], "rb") as f:
                    self.assertEqual(f.read(), fake_bytes)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
