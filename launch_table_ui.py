"""Opens the table OCR UI with the saved key from .env (keys are never regenerated)."""
import pathlib
import sys
import webbrowser

env = dict(
    line.strip().split("=", 1)
    for line in pathlib.Path(__file__).with_name(".env").read_text(encoding="utf-8-sig").splitlines()
    if "=" in line and not line.lstrip().startswith("#")
)
url, key = env.get("TABLE_APP_URL", "").strip('"'), env.get("OCR_API_KEY", "").strip('"')
if not url or not key:
    sys.exit("TABLE_APP_URL or OCR_API_KEY is missing in .env")
webbrowser.open(f"{url.rstrip('/')}/#key={key}")
