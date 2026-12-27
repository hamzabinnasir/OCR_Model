"""OCR Studio: PaddleOCR-VL 1.6 model + web UI that can also call the Qwen app (ocr-single-model).

Deploy: modal deploy modal_inference/modal_app.py ; modal deploy modal_inference/table_app.py
"""
import os
import re
import time
from html.parser import HTMLParser

import modal

MODEL_ID = "PaddlePaddle/PaddleOCR-VL-1.6"
app = modal.App("paddle-table-ocr")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "torchvision", "transformers>=5.0.0", "huggingface_hub[hf_transfer]", "pillow")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/cache"})
)

PADDLE_PROMPTS = {"table": "Table Recognition:", "text": "OCR:",
                  "formula": "Formula Recognition:", "chart": "Chart Recognition:"}
QWEN_PROMPTS = {
    "table": "Extract the table in this image as one HTML <table>. Use rowspan and colspan for merged cells. "
             "Copy every value exactly. Output only the HTML.",
    "text": "",  # modal_app ka apna text prompt (language hint ke sath)
    "formula": "Transcribe the formula in this image as LaTeX. Output only LaTeX.",
    "chart": "Extract the data of this chart as one HTML <table>. Output only the HTML.",
}
TOKEN = re.compile(r"<(fcel|ecel|lcel|ucel|xcel|nl)>")


def parse_otsl(raw: str) -> dict:
    """PaddleOCR ka OTSL output -> cells (row, col, rowspan, colspan, text)."""
    parts = TOKEN.split(raw)
    grid, row = [], []
    for tag, text in zip(parts[1::2], parts[2::2]):
        if tag == "nl":
            grid.append(row)
            row = []
        else:
            row.append((tag, text.strip()))
    if row:
        grid.append(row)
    cols = max((len(r) for r in grid), default=0)
    for r in grid:
        r.extend([("ecel", "")] * (cols - len(r)))
    cells, used = [], set()
    for i, r in enumerate(grid):
        for j, (_, text) in enumerate(r):
            if (i, j) in used:
                continue
            w = 1
            while j + w < cols and r[j + w][0] == "lcel" and (i, j + w) not in used:
                w += 1
            h = 1
            while i + h < len(grid) and all(
                grid[i + h][j + k][0] == ("ucel" if k == 0 else "xcel") and (i + h, j + k) not in used
                for k in range(w)
            ):
                h += 1
            used.update((i + a, j + b) for a in range(h) for b in range(w))
            cells.append({"r": i, "c": j, "rs": h, "cs": w, "text": text})
    return {"rows": len(grid), "cols": cols, "cells": cells}


class _Table(HTMLParser):
    def __init__(self):
        super().__init__()
        self.cells, self.used, self.r, self.c, self.cur, self.done = [], set(), -1, 0, None, False

    def handle_starttag(self, tag, attrs):
        if self.done:
            return
        if tag == "tr":
            self.r, self.c = self.r + 1, 0
        elif tag in ("td", "th") and self.r >= 0:
            a = dict(attrs)
            rs, cs = (min(int(v), 200) if (v := a.get(k) or "").isdigit() and int(v) > 0 else 1
                      for k in ("rowspan", "colspan"))
            while (self.r, self.c) in self.used:
                self.c += 1
            self.used.update((self.r + i, self.c + j) for i in range(rs) for j in range(cs))
            self.cur = {"r": self.r, "c": self.c, "rs": rs, "cs": cs, "text": ""}
            self.cells.append(self.cur)
            self.c += cs

    def handle_data(self, data):
        if self.cur is not None:
            self.cur["text"] += data

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self.cur = None
        elif tag == "table":
            self.done = True


def parse_html(raw: str) -> dict:
    p = _Table()
    p.feed(raw)
    rows = p.r + 1
    cols = max((c["c"] + c["cs"] for c in p.cells), default=0)
    for c in p.cells:
        c["text"] = c["text"].strip()
        c["rs"] = min(c["rs"], rows - c["r"])
    for i in range(rows):  # chhoti rows ko khali cells se bharo
        p.cells += [{"r": i, "c": j, "rs": 1, "cs": 1, "text": ""} for j in range(cols) if (i, j) not in p.used]
    return {"rows": rows, "cols": cols, "cells": p.cells}


@app.cls(image=image, gpu="A10G", volumes={"/cache": hf_cache}, timeout=900, scaledown_window=300)
class TableOCR:
    @modal.enter()
    def load(self):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to("cuda").eval()
        hf_cache.commit()

    @modal.method()
    def read(self, data: bytes, task: str = "table") -> dict:
        import io

        from PIL import Image, ImageOps

        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        img.thumbnail((2000, 2000))
        t0 = time.perf_counter()
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image", "image": img},
                                          {"type": "text", "text": PADDLE_PROMPTS[task]}]}],
            add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
        ).to("cuda")
        out = self.model.generate(**inputs, max_new_tokens=4096, do_sample=False)
        new_ids = out[0][inputs["input_ids"].shape[-1]:]
        raw = self.processor.decode(new_ids, skip_special_tokens=False).replace("</s>", "").strip()
        return {"text": raw, "infer_s": time.perf_counter() - t0, "truncated": len(new_ids) >= 4096}


UI_DIR = os.path.join(os.path.dirname(__file__), "..", "ui")
web_image = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]")
if modal.is_local():
    web_image = web_image.add_local_dir(UI_DIR, "/ui")


@app.function(image=web_image, secrets=[modal.Secret.from_name("ocr-api-key")])
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, Header, HTTPException, Request
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    api = FastAPI()
    api.mount("/samples", StaticFiles(directory="/ui/samples"))

    def check(key: str):
        if key != os.environ["OCR_API_KEY"]:
            raise HTTPException(401, "Wrong access key. Open the app with the launcher file.")

    @api.get("/")
    def home():
        return FileResponse("/ui/app.html")

    @api.post("/read")
    async def start(request: Request, model: str = "paddle", task: str = "table", lang: str = "en",
                    x_api_key: str = Header("")):
        check(x_api_key)
        if model not in ("paddle", "qwen") or task not in PADDLE_PROMPTS:
            raise HTTPException(400, "Unknown model or task")
        data = await request.body()
        if not data or len(data) > 15_000_000:
            raise HTTPException(400, "Image is empty or larger than 15 MB")
        if model == "paddle":
            call = await TableOCR().read.spawn.aio(data, task)
        else:
            qwen = modal.Cls.from_name("ocr-single-model", "OCR")
            call = await qwen().ocr.spawn.aio(data, lang, QWEN_PROMPTS[task])
        return {"id": call.object_id}

    @api.get("/result/{call_id}")
    async def result(call_id: str, model: str = "paddle", task: str = "table", x_api_key: str = Header("")):
        check(x_api_key)
        try:
            r = await modal.FunctionCall.from_id(call_id).get.aio(timeout=0)
        except TimeoutError:
            return {"status": "running"}
        except Exception as e:  # noqa: BLE001
            return {"status": "error", "error": str(e)[:500]}
        out = {"status": "done", "text": r["text"], "seconds": r["infer_s"], "truncated": r.get("truncated", False)}
        if task in ("table", "chart"):
            parsed = (parse_otsl if "<fcel>" in r["text"] or "<ecel>" in r["text"] else parse_html)(r["text"])
            if parsed["cells"]:
                out.update(parsed)
        return out

    return api
