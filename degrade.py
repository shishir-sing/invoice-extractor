import csv, glob, os, random
import numpy as np, fitz
from PIL import Image, ImageFilter

random.seed(11); np.random.seed(11)
SRC, OUT = "data/docs", "data/stress"
LEVELS = {  # blur, max rotation, noise, jpeg quality, scale, crop_top, crop_right
    1: dict(blur=1.0, rot=2, noise=8,  q=70, scale=1.0, ct=0.00, cr=0.00),
    2: dict(blur=1.8, rot=5, noise=18, q=50, scale=0.8, ct=0.00, cr=0.00),
    3: dict(blur=2.8, rot=9, noise=28, q=35, scale=0.6, ct=0.08, cr=0.10),
}
def load(path):
    if path.lower().endswith(".pdf"):
        pix = fitz.open(path)[0].get_pixmap(dpi=150)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return Image.open(path).convert("RGB")

def degrade(im, p):
    w, h = im.size
    im = im.crop((0, int(h*p["ct"]), int(w*(1-p["cr"])), h))
    im = im.rotate(random.uniform(-p["rot"], p["rot"]), expand=True, fillcolor=(95, 90, 85), resample=Image.BICUBIC)
    im = im.resize((int(im.width*p["scale"]), int(im.height*p["scale"])))
    a = np.asarray(im).astype(float)
    a *= np.linspace(0.75, 1.05, a.shape[1])[None, :, None]       # uneven lighting
    a += np.random.normal(0, p["noise"], a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype("uint8")).filter(ImageFilter.GaussianBlur(p["blur"]))

os.makedirs(OUT, exist_ok=True)
for f in sorted(glob.glob(f"{SRC}/*")):
    if not f.lower().endswith((".pdf", ".jpg", ".jpeg", ".png")): continue
    base = os.path.splitext(os.path.basename(f))[0]; im = load(f)
    for lvl, p in LEVELS.items():
        degrade(im, p).save(f"{OUT}/{base}_s{lvl}.jpg", quality=p["q"])

rows = list(csv.reader(open("data/answer_key.csv")))
with open("data/answer_key_stress.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(rows[0])
    for r in rows[1:]:
        for lvl in LEVELS:
            w.writerow([f"{r[0]}_s{lvl}"] + r[1:-1] + [(r[-1] + f" | stress level {lvl}").strip(" |")])
print("images:", len(glob.glob(f"{OUT}/*.jpg")), "| key rows:", len(rows)-1, "x", len(LEVELS))