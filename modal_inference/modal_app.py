"""Single-model OCR server on Modal (vLLM + open-source vision-language model).

Setup  : pip install modal && modal setup
Test   : modal run modal_inference/modal_app.py --image-path datasets/sample/images/01_clean_sentence.png
Deploy : modal deploy modal_inference/modal_app.py      # benchmark isi deployed app ko call karta hai

Model / GPU badalna ho to environment variable se (deploy se pehle):
  PowerShell:  $env:OCR_MODEL="Qwen/Qwen3-VL-32B-Instruct"; $env:OCR_GPU="A100-80GB"
  Model vLLM se supported hona chahiye. Naya model lagaya to dobara `modal deploy` karein.
"""
import os
import time

import modal

APP_NAME = "ocr-single-model"
MODEL_ID = os.environ.get("OCR_MODEL", "Qwen/Qwen3-VL-8B-Instruct")
GPU = os.environ.get("OCR_GPU", "L40S")  # 8B -> L40S/A10G ; 32B -> A100-80GB / H100

MAX_PIXELS = 4_000_000  # is se bari image chhoti ki jati hai (context overflow se bachao)

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)  # weights ek dafa download

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm>=0.11.0", "huggingface_hub[hf_transfer]", "pillow")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/cache", "OCR_MODEL": MODEL_ID})
)

PROMPT = (
    "Read ALL the text in this image exactly as written. "
    "Output only the extracted text, keep line breaks, no explanations, no markdown."
)
LANG_HINT = {
    "en": "The text is English.",
    "ur": "The text is Urdu (right-to-left). Keep the original Urdu script.",
    "ar": "The text is Arabic (right-to-left). Keep the original Arabic script.",
    "mixed": "The text may mix English and Urdu (right-to-left). Keep each original script.",
}


@app.cls(
    image=image,
    gpu=GPU,
    volumes={"/cache": hf_cache},
    timeout=900,
    scaledown_window=300,  # 5 min idle ke baad container band (paisay bachte hain)
)
class OCR:
    @modal.enter()
    def load(self):
        from vllm import LLM, SamplingParams

        t0 = time.perf_counter()
        self.llm = LLM(
            model=os.environ["OCR_MODEL"],
            dtype="bfloat16",
            max_model_len=16384,
            gpu_memory_utilization=0.90,
            limit_mm_per_prompt={"image": 1},
        )
        self.params = SamplingParams(temperature=0.0, max_tokens=4096)
        self.load_s = time.perf_counter() - t0
        hf_cache.commit()

    @modal.method()
    def ocr(self, data: bytes, lang: str = "en", prompt: str = "") -> dict:
        import base64
        import io

        from PIL import Image, ImageOps

        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")  # phone photos seedhi
        scale = (MAX_PIXELS / (img.width * img.height)) ** 0.5
        if scale < 1:
            img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        prompt = prompt or f"{PROMPT} {LANG_HINT.get(lang, '')}".strip()
        messages = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": prompt},
            ],
        }]
        t0 = time.perf_counter()
        out = self.llm.chat(messages, self.params)[0]
        infer_s = time.perf_counter() - t0
        return {
            "text": out.outputs[0].text.strip(),
            "truncated": out.outputs[0].finish_reason == "length",  # True = text adhoora
            "infer_s": infer_s,                       # sirf model ka time (network ke baghair)
            "prompt_tokens": len(out.prompt_token_ids or []),
            "output_tokens": len(out.outputs[0].token_ids),
            "load_s": self.load_s,                    # container start par model load hone ka time
            "model": os.environ["OCR_MODEL"],
        }


UI_FILE = os.path.join(os.path.dirname(__file__), "..", "ui", "index.html")
web_image = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]")
if modal.is_local():
    web_image = web_image.add_local_file(UI_FILE, "/ui/index.html")


@app.function(image=web_image, secrets=[modal.Secret.from_name("ocr-api-key")])
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web():
    """Test UI + API. /ocr job start karta hai, /result/{id} se jawab milta hai (cold start safe)."""
    from fastapi import FastAPI, Header, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse

    api = FastAPI()
    api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    def check(key: str):
        if key != os.environ["OCR_API_KEY"]:
            raise HTTPException(401, "Wrong API key")

    @api.get("/")
    def home():
        return FileResponse("/ui/index.html")

    @api.post("/ocr")
    async def start(request: Request, lang: str = "en", x_api_key: str = Header("")):
        check(x_api_key)
        data = await request.body()
        if not data or len(data) > 15_000_000:
            raise HTTPException(400, "Image khali hai ya 15 MB se bari hai")
        call = await OCR().ocr.spawn.aio(data, lang)
        return {"id": call.object_id}

    @api.get("/result/{call_id}")
    async def result(call_id: str, x_api_key: str = Header("")):
        check(x_api_key)
        try:
            r = await modal.FunctionCall.from_id(call_id).get.aio(timeout=0)
        except TimeoutError:
            return {"status": "running"}
        except Exception as e:  # noqa: BLE001
            return {"status": "error", "error": str(e)[:500]}
        return {"status": "done", **r}

    return api


@app.local_entrypoint()
def main(image_path: str, lang: str = "en"):
    with open(image_path, "rb") as f:
        r = OCR().ocr.remote(f.read(), lang)
    print(r["text"])
    print(f"\n[{r['model']}] infer={r['infer_s']:.2f}s  out_tokens={r['output_tokens']}  load={r['load_s']:.1f}s")
