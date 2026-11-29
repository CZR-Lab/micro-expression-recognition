"""Local application for imported video inference."""
import json
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import tempfile
from threading import Lock
import webbrowser

ROOT = Path(__file__).resolve().parent
GUI = ROOT / "results/final_v3"
ADDRESS = "127.0.0.1:8765"
BUSY = Lock()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(GUI), **kwargs)

    def do_POST(self):
        if (self.path != "/analyze" or self.headers.get("Host") != ADDRESS or
                self.headers.get("Origin") != "http://" + ADDRESS or self.headers.get("X-Video") != "1"):
            self.send_error(403)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= 150*1024*1024:
            self.send_error(413)
            return
        if not BUSY.acquire(False):
            self.send_error(409)
            return
        try:
            from imported_video import analyze
            with tempfile.TemporaryDirectory() as tmp:
                video = Path(tmp)/"input.mp4"
                remaining = size
                with video.open("wb") as out:
                    while remaining:
                        block = self.rfile.read(min(remaining,1024*1024))
                        if not block:
                            raise ValueError("视频传输中断")
                        out.write(block)
                        remaining -= len(block)
                payload = analyze(video)
            status = 200
        except Exception as exc:
            payload, status = {"error": str(exc)}, 422
        finally:
            BUSY.release()
        raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf8")
        self.send_response(status)
        self.send_header("Content-Type","application/json; charset=utf-8")
        self.send_header("Content-Length",str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


if __name__ == "__main__":
    os.chdir(ROOT)
    with ThreadingHTTPServer(("127.0.0.1",8765),Handler) as server:
        url = "http://" + ADDRESS + "/import.html"
        print(url, flush=True)
        webbrowser.open(url)
        server.serve_forever()
