"""Internal Cloudflare Container endpoint; only reachable through authenticated Worker."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock, Thread
from .cloud import Store, work_once
import json

lock = Lock()


def work():
    try:
        print(json.dumps(work_once(Store()), default=str), flush=True)
    except Exception as e:
        print(type(e).__name__, str(e)[:350], flush=True)
    finally:
        lock.release()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()
        self.wfile.write(b"ok")

    def do_POST(self):
        if self.path != "/run":
            self.send_response(404)
            self.end_headers()
            return
        acquired = lock.acquire(blocking=False)
        if acquired:
            Thread(target=work, daemon=True).start()
        self.send_response(202 if acquired else 409)
        self.end_headers()
        self.wfile.write(b"queued" if acquired else b"busy")


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
