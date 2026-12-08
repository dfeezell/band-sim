"""Local test server for the browser UI test.

Serves the repository as static files and answers POST /api/<function> by calling
band_sim.api directly in this Python process. Together with pyodide_stub.js this
lets the page run without downloading Pyodide from the CDN.

    python tests/browser/server.py [port]       # then open http://127.0.0.1:<port>/
"""
import json
import os
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from band_sim import api  # noqa: E402

_LOCK = threading.Lock()  # the solver keeps module-level caches (sweep warm start)


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_POST(self):
        fn = self.path.split("/api/", 1)[1]
        args = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            with _LOCK:
                out = getattr(api, fn)(*args)
            code = 200
        except Exception as e:  # the stub turns a non-200 reply into a JS exception
            out, code = json.dumps({"error": f"{type(e).__name__}: {e}"}), 500
        body = out.encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def start(port=0):
    """Start the server in a background thread; returns (server, port)."""
    srv = ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=ROOT))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


if __name__ == "__main__":
    srv, port = start(int(sys.argv[1]) if len(sys.argv) > 1 else 8765)
    print(f"Serving {ROOT} on http://127.0.0.1:{port}/  (Ctrl-C to stop)")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        srv.shutdown()
