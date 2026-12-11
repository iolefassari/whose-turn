"""Downloading with resume, against a small local server (no internet needed)."""
import http.server
import threading

import numpy as np
import pytest
import soundfile as sf

from whoseturn.audio import audio_path, download, read_wav

PAYLOAD = bytes(range(256)) * 4000   # about 1 MB


class Handler(http.server.BaseHTTPRequestHandler):
    requests = []
    cut_first = False

    def do_GET(self):
        type(self).requests.append(self.headers.get("Range"))
        rng = self.headers.get("Range")
        start = int(rng.split("=")[1].rstrip("-")) if rng else 0
        if start >= len(PAYLOAD):
            self.send_error(416)
            return
        body = PAYLOAD[start:]
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if type(self).cut_first:                 # drop the connection half-way, once
            type(self).cut_first = False
            self.wfile.write(body[: len(body) // 2])
            self.wfile.flush()
            self.connection.close()
            return
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture()
def server(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    Handler.requests, Handler.cut_first = [], False
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/{{m}}.wav"
    httpd.shutdown()


def test_download_once(server, tmp_path):
    path = download("M1", tmp_path, urls=(server,))
    assert path.read_bytes() == PAYLOAD and path == audio_path(tmp_path, "M1")
    download("M1", tmp_path, urls=(server,))
    assert len(Handler.requests) == 1            # the finished file is not requested again


def test_interrupted_download_is_resumed(server, tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    Handler.cut_first = True
    path = download("M2", tmp_path, urls=(server,))
    assert path.read_bytes() == PAYLOAD
    assert Handler.requests[0] is None and Handler.requests[1] == f"bytes={len(PAYLOAD) // 2}-"


def test_read_wav_checks_the_format(tmp_path):
    sf.write(tmp_path / "ok.wav", np.zeros(1600, dtype=np.float32), 16_000)
    sf.write(tmp_path / "bad.wav", np.zeros(800, dtype=np.float32), 8_000)
    wav, sr = read_wav(tmp_path / "ok.wav")
    assert sr == 16_000 and wav.shape == (1600,)
    with pytest.raises(ValueError):
        read_wav(tmp_path / "bad.wav")
