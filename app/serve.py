"""Run ChemFacet in a local browser. Inference is served only on loopback."""
import argparse
import concurrent.futures
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import sys
from threading import BoundedSemaphore
from urllib.parse import urlsplit
import urllib.request
import webbrowser

from runtime.inference import Engine, InputError, DOMAINS, SEED


APP = Path(__file__).resolve().parent
ROOT = APP.parent
HOST = "127.0.0.1"
MAX_BODY = 2 * 1024 * 1024
APP_ID = "chemfacet-pure-topk-20261210"


def page_bytes():
    html = (APP / "ChemFacet.html").read_text(encoding="utf-8")
    if "<head>" not in html or '<meta name="chemfacet-inference"' in html:
        raise RuntimeError("Rebuild the static app with python app/build.py.")
    return html.replace("<head>", '<head>\n<meta name="chemfacet-inference" content="local">', 1).encode("utf-8")


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port, engine):
        super().__init__((HOST, port), Handler)
        self.engine = engine
        self.slots = BoundedSemaphore(6)
        self.worker = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.page = page_bytes()
        self.hosts = {f"{host}:{self.server_port}" for host in (HOST, "localhost")}

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            self.allow_reuse_address = False
        super().server_bind()

    def server_close(self):
        super().server_close()
        if hasattr(self, "worker"):
            self.worker.shutdown(wait=False, cancel_futures=True)


class Handler(BaseHTTPRequestHandler):
    server_version = "ChemFacet"
    sys_version = ""
    timeout = 30

    def log_message(self, *_):
        pass

    def handle(self):
        try:
            super().handle()
        except (ConnectionError, TimeoutError):
            pass

    def _send(self, code, body=b"", mime="application/json; charset=utf-8"):
        zipped = len(body) >= 4096 and "gzip" in self.headers.get("Accept-Encoding", "")
        if zipped:
            body = gzip.compress(body, compresslevel=1, mtime=0)
        self.send_response(code)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Type", mime)
        if zipped:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body and self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status, obj):
        body = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        self._send(status, body.encode("utf-8"))

    def _local(self):
        host = self.headers.get("Host", "").lower()
        origin = self.headers.get("Origin")
        return host in self.server.hosts and (origin is None or origin == "http://" + host)

    def do_GET(self):
        if not self._local():
            return self._json(403, {"error": "Local access only."})
        path = urlsplit(self.path).path
        if path in ("/", "/ChemFacet.html"):
            return self._send(200, self.server.page, "text/html; charset=utf-8")
        if path == "/api/health":
            return self._json(200, dict(app=APP_ID, seed=SEED, domains=DOMAINS,
                                        loaded=list(self.server.engine.models), device="cpu"))
        if path == "/loss-steps.html":
            return self._send(200, (APP / "loss-steps.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/favicon.ico":
            return self._send(204)
        self._json(404, {"error": "Not found."})

    do_HEAD = do_GET

    def do_POST(self):
        if not self._local() or self.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
            return self._json(403, {"error": "Local access only."})
        if self.path != "/api/predict":
            return self._json(404, {"error": "Not found."})
        if self.headers.get_content_type() != "application/json":
            return self._json(415, {"error": "Expected JSON."})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY or self.headers.get("Transfer-Encoding"):
                return self._json(413, {"error": "Input too large or empty."})
            request = json.loads(self.rfile.read(size))
            if not isinstance(request, dict):
                raise ValueError
        except (ValueError, RecursionError):
            return self._json(400, {"error": "Invalid JSON request."})
        language = "en" if request.get("lang") == "en" else "ko"
        if not self.server.slots.acquire(blocking=False):
            return self._json(503, {"error": "다른 입력을 분석 중입니다. 잠시 후 다시 시도해 주세요."
                                    if language == "ko" else "Busy processing other inputs. Please retry shortly."})
        try:
            job = self.server.worker.submit(self.server.engine.predict, request.get("domain"), request.get("input"))
            result = job.result()
        except InputError as exc:
            return self._json(422, {"error": exc.message(language)})
        except Exception as exc:
            # No input strings or predictions in the terminal or on disk.
            if sys.stderr:
                print("Inference error", type(exc).__name__, file=sys.stderr, flush=True)
            message = ("로컬 추론을 완료하지 못했습니다. 모델 파일과 실행 환경을 확인해 주세요."
                       if language == "ko" else "Local inference failed. Check the model files and runtime.")
            return self._json(500, {"error": message})
        finally:
            self.server.slots.release()
        self._json(200, result)


def is_running(url):
    try:
        with urllib.request.urlopen(url + "api/health", timeout=2) as response:
            return json.load(response).get("app") == APP_ID
    except (OSError, ValueError, AttributeError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--weights", type=Path, default=os.getenv("CHEMFACET_WEIGHTS", ROOT / "weights" / "downloads"))
    parser.add_argument("--cache", type=Path, default=os.getenv("CHEMFACET_CACHE", ROOT / "cache"))
    parser.add_argument("--threads", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--open", action="store_true", help="Open the app in the default browser")
    args = parser.parse_args()
    if not 0 < args.port < 65536 or args.threads < 1:
        parser.error("Invalid port or thread count.")
    url = f"http://{HOST}:{args.port}/"
    if is_running(url):
        if args.open:
            webbrowser.open(url)
        if sys.stdout:
            print("Already running at", url)
        return
    missing = [row["file"] for row in json.loads((ROOT / "weights" / "manifest.json").read_text("utf-8"))
               if row["file"].startswith(("smiles-mlm.", "protein-mlm.", "heads-protein-", "heads-smiles-"))
               and not (args.weights / row["file"]).is_file()]
    if missing:
        parser.error("Missing files in " + str(args.weights) + "\n" + "\n".join(missing))
    engine = Engine(args.weights, args.cache, args.threads)
    with LocalServer(args.port, engine) as server:
        if sys.stdout:
            print("ChemFacet", url, flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
