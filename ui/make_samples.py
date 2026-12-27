"""Sample table images banata hai (ui/samples). Ground truth isi file mein hai."""
import pathlib

from PIL import Image, ImageDraw, ImageFont

OUT = pathlib.Path(__file__).with_name("samples")
# har cell: (row, col, rowspan, colspan, text)


def grid(rows):
    return [(r, c, 1, 1, t) for r, row in enumerate(rows) for c, t in enumerate(row)]


SAMPLES = {
    "simple": grid([["Item", "Qty", "Price"], ["Pen", "12", "240"], ["Notebook", "5", "750"], ["Marker", "8", "480"]]),
    "invoice": grid([["No", "Description", "Qty", "Rate", "Amount"], ["1", "Web design", "1", "45,000", "45,000"],
                     ["2", "Chatbot setup", "2", "30,000", "60,000"], ["3", "Hosting (year)", "1", "12,500", "12,500"]])
    + [(4, 0, 1, 4, "Total"), (4, 4, 1, 1, "117,500")],
    "merged": [(0, 0, 2, 1, "Student"), (0, 1, 1, 2, "Marks"), (0, 3, 2, 1, "Grade"), (1, 1, 1, 1, "Math"),
               (1, 2, 1, 1, "Physics")] + [(r + 2, c, 1, 1, t) for r, row in enumerate(
                   [["Ali", "88", "79", "A"], ["Sara", "92", "95", "A+"], ["Bilal", "67", "71", "B"]])
                   for c, t in enumerate(row)],
}
SAMPLES["scan"] = SAMPLES["invoice"]


def draw(cells):
    rows = max(r + h for r, _, h, _, _ in cells)
    cols = max(c + w for _, c, _, w, _ in cells)
    widths = [240 if cols == 5 and i == 1 else 150 for i in range(cols)]
    xs = [30 + sum(widths[:i]) for i in range(cols + 1)]
    img = Image.new("RGB", (xs[-1] + 30, rows * 55 + 60), "white")
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype("arial.ttf", 22)
    for r, c, h, w, text in cells:
        box = (xs[c], 30 + r * 55, xs[c + w], 30 + (r + h) * 55)
        d.rectangle(box, outline="black", width=2)
        d.text((box[0] + 12, (box[1] + box[3]) / 2), text, fill="black", font=font, anchor="lm")
    return img


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, cells in SAMPLES.items():
        img = draw(cells)
        if name == "scan":  # tirchi, dhundli, grey "photo"
            from PIL import ImageFilter

            img = img.convert("L").rotate(2.5, expand=True, fillcolor=225).filter(ImageFilter.GaussianBlur(0.8))
        img.save(OUT / f"{name}.png")
    print("ok")
