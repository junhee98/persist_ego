"""Serve the DA3 web viewer.  /  -> code/viewer/,  /data/<seq>/... -> output/<seq>/viewer/...,  /seqs.json -> exported seqs."""

import argparse
import json
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PERSIST_EGO = Path(__file__).resolve().parents[1]
VIEWER_DIR = PERSIST_EGO / "code/viewer"


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, output_dir: Path, **kw):
        self.output_dir = output_dir
        super().__init__(*a, directory=str(VIEWER_DIR), **kw)

    def translate_path(self, path):
        path = path.split("?", 1)[0]
        if path.startswith("/data/"):
            seq, _, rest = path[len("/data/"):].partition("/")
            return str(self.output_dir / os.path.basename(seq) / "viewer" / os.path.normpath("/" + rest).lstrip("/"))
        return super().translate_path(path)

    def end_headers(self):
        # outputs are re-exported in place: make browsers revalidate (cheap 304 via Last-Modified) instead of reusing
        # stale index.json / data files from their heuristic cache
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_GET(self):
        if self.path.split("?", 1)[0] == "/seqs.json":
            seqs = sorted(p.parent.parent.name for p in self.output_dir.glob("*/viewer/meta.json"))
            body = json.dumps(seqs).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8888)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    args = ap.parse_args()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), partial(Handler, output_dir=Path(args.output)))
    print(f"serving on http://0.0.0.0:{args.port}")
    server.serve_forever()
