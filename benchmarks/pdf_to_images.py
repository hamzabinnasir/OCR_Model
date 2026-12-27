"""PDF ke pages ko images mein convert karo.
Usage: python benchmarks/pdf_to_images.py file.pdf datasets/sample/images --dpi 200
"""
import sys
from pathlib import Path
import pymupdf

pdf, out = Path(sys.argv[1]), Path(sys.argv[2])
dpi = int(sys.argv[sys.argv.index("--dpi") + 1]) if "--dpi" in sys.argv else 200
out.mkdir(parents=True, exist_ok=True)
with pymupdf.open(pdf) as doc:
    for i, page in enumerate(doc, 1):
        page.get_pixmap(dpi=dpi).save(out / f"{pdf.stem}_p{i:03d}.png")
print("Done")
