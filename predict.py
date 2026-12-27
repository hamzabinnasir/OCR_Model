"""Deployed model se image / folder / PDF ka text nikalo.

Pehle : modal deploy modal_inference/modal_app.py
Usage : python predict.py <image | folder | file.pdf> [--lang ur] [--out results/text] [--dpi 200]
"""
import argparse
import sys
from pathlib import Path

from benchmarks.run_benchmark import IMG_EXT, call_with_retry, clean_text, connect


def pages(src: Path, dpi: int):
    """(output naam, image bytes) deta hai."""
    files = sorted(src.iterdir()) if src.is_dir() else [src]
    for f in files:
        ext = f.suffix.lower()
        if ext in IMG_EXT:
            yield f"{f.stem}_{ext[1:]}", f.read_bytes()
        elif ext == ".pdf":
            import pymupdf
            with pymupdf.open(f) as doc:
                for i, page in enumerate(doc, 1):
                    yield f"{f.stem}_p{i:03d}", page.get_pixmap(dpi=dpi).tobytes("png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("--lang", default="en", help="en | ur | ar | mixed")
    ap.add_argument("--out", type=Path, default=Path("results/text"))
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args()
    if not a.input.exists():
        sys.exit(f"Nahi mila: {a.input}")

    model = connect("ocr-single-model", "OCR")
    a.out.mkdir(parents=True, exist_ok=True)
    done = failed = 0
    for name, data in pages(a.input, a.dpi):
        r, err = call_with_retry(model, data, a.lang)
        if r is None:
            failed += 1
            print(f"[FAIL] {name}: {err[:120]}")
            continue
        (a.out / f"{name}.txt").write_text(clean_text(r["text"]), encoding="utf-8")
        done += 1
        print(f"[OK] {name} ({r['infer_s']:.2f}s)" + ("  WARNING: text adhoora" if r.get("truncated") else ""))
    print(f"Done: {done}, failed: {failed} -> {a.out}")
    if failed or not done:
        sys.exit(1)


if __name__ == "__main__":
    main()
