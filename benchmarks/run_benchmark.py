"""Single-model OCR benchmark (model Modal par deployed hota hai).

Pehle (ek baar):   modal deploy modal_inference/modal_app.py
Phir:              python benchmarks/run_benchmark.py --datasets sample
                   python benchmarks/run_benchmark.py --datasets en_printed ur_printed --lang ur --gpu-price-per-hour 1.10

Output (results/ mein):
  <model>_<dataset>.csv      per-image: CER, WER, time, tokens, prediction
  summary_<model>.csv        per-dataset + ALL ka summary table
"""
import argparse
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.metrics import cer, wer  # noqa: E402

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def clean_text(text: str) -> str:
    """Agar model ne ```code fence``` laga diya ho to hata do."""
    text = re.sub(r"^```[a-zA-Z]*\n?", "", (text or "").strip())
    return re.sub(r"\n?```$", "", text).strip()


def connect(app_name: str, cls_name: str):
    import modal
    return modal.Cls.from_name(app_name, cls_name)()


def call_with_retry(model, data: bytes, lang: str, retries: int = 2):
    err = ""
    for i in range(retries + 1):
        try:
            return model.ocr.remote(data, lang), ""
        except Exception as e:  # noqa: BLE001
            err = str(e)
            time.sleep(2 * (i + 1))
    return None, err


def list_images(ds: Path, limit: int):
    imgs = sorted(p for p in (ds / "images").iterdir() if p.suffix.lower() in IMG_EXT)
    return imgs[:limit] if limit else imgs


def summarize(df: pd.DataFrame, price_per_hour: float) -> dict:
    ok = df[df["error"].fillna("") == ""]
    avg_infer = ok["infer_s"].mean() if len(ok) else float("nan")
    tok_s = ok["output_tokens"].sum() / ok["infer_s"].sum() if len(ok) and ok["infer_s"].sum() else float("nan")
    return {
        "images": len(df), "failed": len(df) - len(ok),
        "CER_mean": df["cer"].mean(), "CER_median": df["cer"].median(),
        "WER_mean": df["wer"].mean(),
        "avg_infer_s": avg_infer, "avg_wall_s": ok["wall_s"].mean() if len(ok) else float("nan"),
        "p95_wall_s": ok["wall_s"].quantile(0.95) if len(ok) else float("nan"),
        "out_tokens_per_s": tok_s,
        "est_cost_per_1000_img_usd": avg_infer * 1000 / 3600 * price_per_hour if price_per_hour else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["sample"])
    ap.add_argument("--lang", default="en", help="en | ur | ar | mixed (prompt hint)")
    ap.add_argument("--limit", type=int, default=0, help="har dataset se sirf itni images (0 = sab)")
    ap.add_argument("--gpu-price-per-hour", type=float, default=0.0, help="Modal pricing page se GPU rate (USD)")
    ap.add_argument("--app", default="ocr-single-model")
    ap.add_argument("--cls", default="OCR")
    a = ap.parse_args()

    datasets, langs = {}, {}
    for spec in a.datasets:  # "name" ya "name:lang"
        d, _, lang = spec.partition(":")
        if not (ROOT / "datasets" / d / "images").is_dir():
            sys.exit(f"Folder nahi mila: datasets/{d}/images")
        datasets[d], langs[d] = list_images(ROOT / "datasets" / d, a.limit), lang or a.lang
    for d, imgs in datasets.items():
        if not imgs:
            sys.exit(f"Koi image nahi mili: datasets/{d}/images")

    print(f"Modal app '{a.app}' se connect ho raha hoon...")
    model = connect(a.app, a.cls)

    first = next(iter(datasets.values()))[0]
    print("Warm-up (cold start mein model load hota hai, 1 se 5 minute lag sakte hain)...")
    t0 = time.perf_counter()
    warm, err = call_with_retry(model, first.read_bytes(), langs[next(iter(datasets))])
    cold_start_s = time.perf_counter() - t0
    if warm is None:
        sys.exit(f"Warm-up fail: {err}\nKya aap ne `modal deploy modal_inference/modal_app.py` chalaya?")
    model_name = warm.get("model", "model")
    slug = re.sub(r"[^\w.-]+", "_", model_name)
    print(f"Model: {model_name} | cold start (pehli call): {cold_start_s:.1f}s | server load: {warm['load_s']:.1f}s")

    all_rows, summaries = [], []
    for ds_name, imgs in datasets.items():
        print(f"\n=== {ds_name} ({len(imgs)} images) ===")
        rows = []
        for img in imgs:
            label = ROOT / "datasets" / ds_name / "labels" / f"{img.stem}.txt"
            ref = label.read_text(encoding="utf-8") if label.exists() else ""
            t0 = time.perf_counter()
            r, err = call_with_retry(model, img.read_bytes(), langs[ds_name])
            wall = time.perf_counter() - t0
            text = clean_text(r["text"]) if r else ""
            rows.append({
                "model": model_name, "dataset": ds_name, "image": img.name,
                "cer": round(cer(ref, text), 4) if ref and r else None,
                "wer": round(wer(ref, text), 4) if ref and r else None,
                "infer_s": round(r["infer_s"], 3) if r else None,
                "wall_s": round(wall, 3),
                "prompt_tokens": r["prompt_tokens"] if r else None,
                "output_tokens": r["output_tokens"] if r else None,
                "truncated": r.get("truncated") if r else None,
                "error": err, "prediction": text,
            })
            print(f"  {img.name}: CER={rows[-1]['cer']}  infer={rows[-1]['infer_s']}s" + (f"  ERROR: {err[:80]}" if err else ""))
        df = pd.DataFrame(rows)
        df[["cer", "wer"]] = df[["cer", "wer"]].apply(pd.to_numeric)  # bina label wali images = NaN
        out = ROOT / "results" / f"{slug}_{ds_name}.csv"
        out.parent.mkdir(exist_ok=True)
        df.to_csv(out, index=False, encoding="utf-8-sig")
        summaries.append({"dataset": ds_name, **summarize(df, a.gpu_price_per_hour)})
        all_rows.append(df)

    if len(all_rows) > 1:
        summaries.append({"dataset": "ALL", **summarize(pd.concat(all_rows), a.gpu_price_per_hour)})
    summary = pd.DataFrame(summaries).round(4)
    summary.insert(0, "model", model_name)
    summary["cold_start_s"] = round(cold_start_s, 1)
    sp = ROOT / "results" / f"summary_{slug}.csv"
    summary.to_csv(sp, index=False)
    print("\n" + summary.drop(columns=["model"]).to_string(index=False))

    worst = pd.concat(all_rows).sort_values("cer", ascending=False).head(5)
    print("\nSab se mushkil 5 images (CER):")
    print(worst[["dataset", "image", "cer", "wer"]].to_string(index=False))
    print(f"\nSaved -> {sp}")


if __name__ == "__main__":
    main()
