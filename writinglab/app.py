"""Local-only transparent editing assistant. It does not call a model or score evasion."""
from __future__ import annotations
import argparse
import json
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from .edits import suggestions, transform

ROOT = Path(__file__).resolve().parents[1]


def edit_request(payload):
    if not isinstance(payload, dict):
        raise ValueError("请求必须是JSON对象。")
    text = payload.get("text")
    if not isinstance(text, str) or not text.strip() or len(text) > 30000:
        raise ValueError("请输入1至30000字的研究或授权文本。")
    if payload.get("authorized") is not True:
        raise ValueError("请确认你有权处理此文本。")
    source = payload.get("source", "unspecified")
    if source not in ("self_written", "licensed_human", "licensed_ai", "unspecified"):
        raise ValueError("来源声明无效。")
    revised, log = transform(text, payload.get("variant", "combined"))
    return dict(text=revised, edit_log=log, suggestions=suggestions(text),
        provenance={"time": datetime.now(timezone.utc).isoformat(), "declared_source": source,
                    "source_verified": False, "assistance": "fixed_rule_editing", "watermark_operations": "none"})


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        content = (ROOT / "web/index.html").read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self):
        if self.path != "/api/edit":
            self.send_error(404)
            return
        try:
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                raise ValueError("只接受JSON。")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 150000:
                raise ValueError("请求大小无效。")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            output = edit_request(payload)
            status = 200
        except (ValueError, TypeError, KeyError) as error:
            output, status = {"error": str(error)}, 400
        content = json.dumps(output, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"本地写作辅助工具：http://127.0.0.1:{args.port}（不保存输入；Ctrl+C退出）", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
