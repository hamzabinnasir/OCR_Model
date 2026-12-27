"""Test UI local chalao: python run.py  (.env se URL aur key khud bhar jati hain)."""
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def page() -> bytes:
    lines = (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines()
    env = dict(l.strip().split("=", 1) for l in lines if "=" in l and not l.startswith("#"))
    fill = (
        "<script>"
        f"document.getElementById('url').value={json.dumps(env['OCR_API_URL'])};"
        f"document.getElementById('key').value={json.dumps(env['OCR_API_KEY'])};"
        "</script></body>"
    )
    return (ROOT / "ui" / "index.html").read_text(encoding="utf-8").replace("</body>", fill).encode()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        # Sirf isi PC ke address se page do, is mein key hoti hai
        if self.path != "/" or self.headers.get("Host", "").split(":")[0] not in ("127.0.0.1", "localhost"):
            self.send_error(404)
            return
        body = page()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    server = HTTPServer(("127.0.0.1", 8000), Handler)
    print("UI: http://127.0.0.1:8000   (band karne ke liye Ctrl+C)")
    webbrowser.open("http://127.0.0.1:8000")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
