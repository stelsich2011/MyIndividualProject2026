"""Generate synthetic OGE handwriting-like line images for recognizer training.

Output dataset is compatible with finetune_neural_recognizer.py:
  images.npz (N,3,48,W uint8), labels.json, dataset.json, annotations_snapshot.jsonl
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT / "src"))
from oge_checker.personal import FIRST_NAMES
from oge_checker.recognize import recognizer_canvas

CYR = "\u0410\u0411\u0412\u0413\u0414\u0415\u0401\u0416\u0417\u0418\u0419\u041A\u041B\u041C\u041D\u041E\u041F\u0420\u0421\u0422\u0423\u0424\u0425\u0426\u0427\u0428\u0429\u042A\u042B\u042C\u042D\u042E\u042F"
LAT = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIG = "0123456789"
CLASS_LETTERS = "\u0410\u0411\u0412\u0413\u0414\u0415\u041A\u041C\u041D\u041F\u0421"


def find_fonts(limit=40):
    candidates = []
    dirs = [Path("C:/Windows/Fonts"), ROOT / "fonts", ROOT / "assets" / "fonts"]
    for d in dirs:
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if p.suffix.lower() in (".ttf", ".otf", ".ttc"):
                candidates.append(p)
    preferred = ["segoepr", "segoesc", "comic", "calibri", "arial", "times", "tahoma", "verdana", "cour", "consola"]
    def score(p):
        name = p.stem.lower()
        for i, k in enumerate(preferred):
            if k in name:
                return i
        return len(preferred)
    candidates = sorted(set(candidates), key=lambda p: (score(p), str(p).lower()))
    fonts = []
    for p in candidates:
        try:
            ImageFont.truetype(str(p), 32)
            fonts.append(p)
        except Exception:
            continue
        if len(fonts) >= limit:
            break
    return fonts


def load_font(path, size):
    try:
        return ImageFont.truetype(str(path), size)
    except Exception:
        return ImageFont.load_default()


def sample_fio(rng):
    surnames = ["\u0418\u0412\u0410\u041D\u041E\u0412","\u041F\u0415\u0422\u0420\u041E\u0412","\u0421\u0418\u0414\u041E\u0420\u041E\u0412","\u0421\u041C\u0418\u0420\u041D\u041E\u0412","\u041A\u0423\u0417\u041D\u0415\u0426\u041E\u0412","\u041F\u041E\u041F\u041E\u0412","\u0421\u041E\u041A\u041E\u041B\u041E\u0412","\u041B\u0415\u0411\u0415\u0414\u0415\u0412","\u041A\u041E\u0417\u041B\u041E\u0412","\u041D\u041E\u0412\u0418\u041A\u041E\u0412","\u041C\u041E\u0420\u041E\u0417\u041E\u0412","\u0412\u041E\u041B\u041A\u041E\u0412","\u0421\u041E\u041B\u041E\u0412\u042C\u0401\u0412","\u0412\u0410\u0421\u0418\u041B\u042C\u0415\u0412","\u0417\u0410\u0419\u0426\u0415\u0412","\u041F\u0410\u0412\u041B\u041E\u0412","\u0421\u0415\u041C\u0401\u041D\u041E\u0412","\u0413\u041E\u041B\u0423\u0411\u0415\u0412","\u0412\u0418\u041D\u041E\u0413\u0420\u0410\u0414\u041E\u0412","\u0411\u041E\u0413\u0414\u0410\u041D\u041E\u0412","\u0412\u041E\u0420\u041E\u0411\u042C\u0401\u0412","\u0424\u0401\u0414\u041E\u0420\u041E\u0412","\u041C\u0418\u0425\u0410\u0419\u041B\u041E\u0412","\u0411\u0415\u041B\u042F\u0415\u0412","\u0422\u0410\u0420\u0410\u0421\u041E\u0412","\u0411\u0415\u041B\u041E\u0412","\u041A\u041E\u041C\u0410\u0420\u041E\u0412","\u041E\u0420\u041B\u041E\u0412","\u041A\u0418\u0421\u0415\u041B\u0401\u0412","\u041C\u0410\u041A\u0410\u0420\u041E\u0412","\u0410\u041D\u0414\u0420\u0415\u0415\u0412","\u041A\u041E\u0412\u0410\u041B\u0401\u0412","\u0418\u041B\u042C\u0418\u041D","\u0413\u0423\u0421\u0415\u0412","\u0422\u0418\u0422\u041E\u0412","\u041A\u0423\u0414\u0420\u042F\u0412\u0426\u0415\u0412","\u0411\u0410\u0420\u0410\u041D\u041E\u0412","\u041A\u0423\u041B\u0418\u041A\u041E\u0412","\u0410\u041B\u0415\u041A\u0421\u0415\u0415\u0412","\u0421\u0422\u0415\u041F\u0410\u041D\u041E\u0412","\u042F\u041A\u041E\u0412\u041B\u0415\u0412","\u0421\u041E\u0420\u041E\u041A\u0418\u041D","\u0421\u0415\u0420\u0413\u0415\u0415\u0412","\u0420\u041E\u041C\u0410\u041D\u041E\u0412","\u0417\u0410\u0425\u0410\u0420\u041E\u0412","\u0411\u041E\u0420\u0418\u0421\u041E\u0412","\u041A\u041E\u0420\u041E\u041B\u0401\u0412","\u0413\u0415\u0420\u0410\u0421\u0418\u041C\u041E\u0412","\u041F\u041E\u041D\u041E\u041C\u0410\u0420\u0401\u0412","\u0413\u0420\u0418\u0413\u041E\u0420\u042C\u0415\u0412","\u041D\u0418\u041A\u041E\u041B\u0410\u0415\u041D\u041A\u041E","\u042F\u0420\u042B\u0413\u0418\u041D","\u0429\u0415\u0420\u0411\u0410\u041A\u041E\u0412","\u0416\u0423\u041A\u041E\u0412","\u0426\u0412\u0415\u0422\u041A\u041E\u0412","\u0425\u0410\u0420\u0418\u0422\u041E\u041D\u041E\u0412","\u0428\u0415\u0421\u0422\u0410\u041A\u041E\u0412","\u0415\u0424\u0418\u041C\u041E\u0412","\u0401\u041B\u041A\u0418\u041D","\u0411\u042B\u041A\u041E\u0412","\u0427\u0415\u0420\u041D\u042B\u0428\u0401\u0412","\u0428\u0423\u041B\u042C\u0413\u0410"]
    names = sorted(set(FIRST_NAMES)) or ["\u0418\u0412\u0410\u041D","\u0410\u041D\u041D\u0410","\u041C\u0410\u0420\u0418\u042F","\u0421\u0415\u041C\u0401\u041D","\u0413\u041B\u0415\u0411","\u041C\u0410\u0422\u0412\u0415\u0419","\u0421\u0422\u0415\u041F\u0410\u041D","\u0415\u041A\u0410\u0422\u0415\u0420\u0418\u041D\u0410","\u0410\u041D\u0414\u0420\u0415\u0419","\u0414\u041C\u0418\u0422\u0420\u0418\u0419","\u042F\u041D\u0410"]
    patronymics = ["\u0418\u0412\u0410\u041D\u041E\u0412\u0418\u0427","\u0418\u0412\u0410\u041D\u041E\u0412\u041D\u0410","\u041F\u0415\u0422\u0420\u041E\u0412\u0418\u0427","\u041F\u0415\u0422\u0420\u041E\u0412\u041D\u0410","\u0421\u0415\u0420\u0413\u0415\u0415\u0412\u0418\u0427","\u0421\u0415\u0420\u0413\u0415\u0415\u0412\u041D\u0410","\u0410\u041B\u0415\u041A\u0421\u0415\u0415\u0412\u0418\u0427","\u0410\u041B\u0415\u041A\u0421\u0415\u0415\u0412\u041D\u0410","\u0410\u041D\u0414\u0420\u0415\u0415\u0412\u0418\u0427","\u0410\u041D\u0414\u0420\u0415\u0415\u0412\u041D\u0410","\u0414\u041C\u0418\u0422\u0420\u0418\u0415\u0412\u0418\u0427","\u0414\u041C\u0418\u0422\u0420\u0418\u0415\u0412\u041D\u0410","\u0415\u0412\u0413\u0415\u041D\u042C\u0415\u0412\u0418\u0427","\u0415\u0412\u0413\u0415\u041D\u042C\u0415\u0412\u041D\u0410","\u041C\u0418\u0425\u0410\u0419\u041B\u041E\u0412\u0418\u0427","\u041C\u0418\u0425\u0410\u0419\u041B\u041E\u0412\u041D\u0410","\u0412\u041B\u0410\u0414\u0418\u041C\u0418\u0420\u041E\u0412\u0418\u0427","\u0412\u041B\u0410\u0414\u0418\u041C\u0418\u0420\u041E\u0412\u041D\u0410","\u041D\u0418\u041A\u041E\u041B\u0410\u0415\u0412\u0418\u0427","\u041D\u0418\u041A\u041E\u041B\u0410\u0415\u0412\u041D\u0410","\u042E\u0420\u042C\u0415\u0412\u0418\u0427","\u042E\u0420\u042C\u0415\u0412\u041D\u0410","\u041E\u041B\u0415\u0413\u041E\u0412\u0418\u0427","\u041E\u041B\u0415\u0413\u041E\u0412\u041D\u0410","\u0418\u0413\u041E\u0420\u0415\u0412\u0418\u0427","\u0418\u0413\u041E\u0420\u0415\u0412\u041D\u0410","\u041F\u0410\u0412\u041B\u041E\u0412\u0418\u0427","\u041F\u0410\u0412\u041B\u041E\u0412\u041D\u0410","\u0410\u0420\u0422\u0401\u041C\u041E\u0412\u0418\u0427","\u0410\u0420\u0422\u0401\u041C\u041E\u0412\u041D\u0410","\u0413\u0420\u0418\u0413\u041E\u0420\u042C\u0415\u0412\u0418\u0427","\u0413\u0420\u0418\u0413\u041E\u0420\u042C\u0415\u0412\u041D\u0410"]
    kind = rng.choice(["surname", "first_name", "patronymic"])
    if kind == "surname":
        text = rng.choice(surnames)
    elif kind == "first_name":
        text = rng.choice(names)
    else:
        text = rng.choice(patronymics)
    if rng.random() < 0.12 and "\u0415" in text:
        text = text.replace("\u0415", "\u0401", 1)
    return text, kind


def sample_number(rng):
    r = rng.random()
    if r < 0.35:
        text = str(rng.randint(0, 9999))
    elif r < 0.55:
        a, b = rng.randint(0, 99), rng.randint(0, 999)
        sep = "," if rng.random() < 0.85 else "."
        text = f"{a}{sep}{b}"
        if rng.random() < 0.25:
            text = "-" + text
    elif r < 0.75:
        text = "".join(str(rng.randint(0, 9)) for _ in range(rng.randint(2, 6)))
    elif r < 0.9:
        text = str(rng.randint(-50, 50))
        if text == "-0":
            text = "0"
    else:
        text = f"-{rng.randint(0,20)},{rng.randint(1,99)}"
    return text, "answer_numeric"


def sample_alpha(rng):
    r = rng.random()
    if r < 0.35:
        words = ["\u041F\u0420\u0410\u0412\u0414\u0410","\u041B\u042E\u0411\u041E\u0412\u042C","\u0421\u0412\u041E\u0411\u041E\u0414\u0410","\u041C\u0418\u0420","\u0414\u041E\u0411\u0420\u041E","\u0427\u0415\u0421\u0422\u042C","\u0421\u0415\u041C\u042C\u042F","\u0428\u041A\u041E\u041B\u0410","\u0423\u0427\u0401\u0411\u0410","\u0420\u041E\u0414\u0418\u041D\u0410","\u0417\u041D\u0410\u041D\u0418\u0415","\u0414\u0420\u0423\u0416\u0411\u0410","\u0422\u0420\u0423\u0414","\u0412\u041E\u041B\u042F","\u042F\u0417\u042B\u041A","\u0401\u0416","\u0429\u0423\u041A\u0410","\u0426\u0415\u041D\u0410","\u0416\u0418\u0417\u041D\u042C","\u0427\u0423\u0414\u041E","\u0428\u0401\u041F\u041E\u0422","\u0426\u042B\u041F\u041B\u0401\u041D\u041E\u041A"]
        text = rng.choice(words)
    elif r < 0.55:
        words = ["CPU","RAM","ROM","HTML","CSS","HTTP","USB","LAN","WAN","PDF","AI","OS","BIOS","SSD","PNG","JPG","TXT","XML"]
        text = rng.choice(words)
    elif r < 0.75:
        pool = "\u0410\u0411\u0412\u0413\u0414\u0415\u0416\u0417\u0418\u041A\u041B\u041C\u041D\u041E\u041F\u0420\u0421\u0422\u0423\u0424\u0425\u0426\u0427\u0428\u0429\u042D\u042E\u042F" + LAT[:12] + DIG
        text = "".join(rng.choice(pool) for _ in range(rng.randint(2, 6)))
    else:
        text = "".join(rng.choice(CYR) for _ in range(rng.randint(3, 8)))
    return text, "answer_text"


def sample_class(rng):
    num = rng.choice(["8", "9", "10", "11"])
    letter = rng.choice(CLASS_LETTERS)
    return f"{num}{letter}", "class"


def render_cells(text, font_path, rng, np_rng):
    cell_w = rng.randint(28, 40)
    cell_h = rng.randint(44, 56)
    margin_x = 20
    margin_y = 16
    w = margin_x * 2 + max(1, len(text)) * cell_w
    h = margin_y * 2 + cell_h
    img = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(img)

    if rng.random() < 0.85:
        grid_col = rng.randint(180, 235)
        for i in range(len(text) + 1):
            x = margin_x + i * cell_w + rng.randint(-1, 1)
            draw.line([(x, margin_y - 4), (x, margin_y + cell_h + 4)], fill=grid_col, width=1)
        for yy in (margin_y - 4, margin_y + cell_h + 4):
            draw.line([(margin_x, yy), (margin_x + len(text) * cell_w, yy)], fill=grid_col, width=1)
        if rng.random() < 0.5:
            ymid = margin_y + cell_h // 2 + rng.randint(-2, 2)
            for i in range(len(text)):
                x0 = margin_x + i * cell_w + rng.randint(2, 6)
                x1 = margin_x + (i + 1) * cell_w - rng.randint(2, 6)
                if x1 > x0:
                    draw.line([(x0, ymid), (x1, ymid)], fill=min(255, grid_col + rng.randint(0, 15)), width=1)

    for i, ch in enumerate(text):
        font_size = int(cell_h * rng.uniform(0.55, 0.95))
        font = load_font(font_path, font_size)
        patch = Image.new("L", (cell_w * 2, cell_h * 2), 255)
        pd = ImageDraw.Draw(patch)
        bbox = pd.textbbox((0, 0), ch, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = (patch.size[0] - tw) // 2 - bbox[0]
        ty = (patch.size[1] - th) // 2 - bbox[1]
        ink = rng.randint(0, 60)
        pd.text((tx, ty), ch, fill=ink, font=font)
        angle = rng.uniform(-7, 7)
        scale = rng.uniform(0.85, 1.15)
        patch = patch.rotate(angle, resample=Image.BILINEAR, expand=False, fillcolor=255)
        nw, nh = max(1, int(patch.size[0] * scale)), max(1, int(patch.size[1] * scale))
        patch = patch.resize((nw, nh), Image.BILINEAR)
        cx, cy = nw // 2, nh // 2
        x0 = cx - cell_w // 2
        y0 = cy - cell_h // 2
        patch = patch.crop((x0, y0, x0 + cell_w, y0 + cell_h))
        arr = np.array(patch)
        if rng.random() < 0.25:
            arr = cv2.erode(arr, np.ones((2, 2), np.uint8), iterations=1)
        elif rng.random() < 0.2:
            arr = cv2.dilate(arr, np.ones((2, 2), np.uint8), iterations=1)
        jx = rng.randint(-3, 3)
        jy = rng.randint(-2, 2)
        px = margin_x + i * cell_w + jx
        py = margin_y + jy
        dest = np.array(img)
        y1, y2 = max(0, py), min(h, py + cell_h)
        x1, x2 = max(0, px), min(w, px + cell_w)
        sy1, sy2 = y1 - py, y1 - py + (y2 - y1)
        sx1, sx2 = x1 - px, x1 - px + (x2 - x1)
        if y2 > y1 and x2 > x1:
            dest[y1:y2, x1:x2] = np.minimum(dest[y1:y2, x1:x2], arr[sy1:sy2, sx1:sx2])
        img = Image.fromarray(dest)

    arr = np.array(img)
    if rng.random() < 0.35:
        arr = cv2.GaussianBlur(arr, (3, 3), 0)
    if rng.random() < 0.35:
        noise = np_rng.normal(0, rng.uniform(2, 8), arr.shape)
        arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    arr = np.where(arr > 248, 255, arr).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)


def make_sample(rng, np_rng, fonts):
    p = rng.random()
    if p < 0.35:
        text, kind = sample_fio(rng)
    elif p < 0.70:
        text, kind = sample_number(rng)
    elif p < 0.90:
        text, kind = sample_alpha(rng)
    else:
        text, kind = sample_class(rng)
    text = str(text).strip().upper()
    if not text:
        text = "0"
    font_path = str(rng.choice(fonts)) if fonts else None
    img = render_cells(text, font_path, rng, np_rng)
    canvas, _, _ = recognizer_canvas(img, preserve_small_marks=(kind not in ("surname", "first_name", "patronymic")))
    return canvas.astype(np.uint8), text, kind, font_path


def main():
    ap = argparse.ArgumentParser(description="Generate synthetic OGE handwriting dataset (recognizer_canvas-compatible).")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--num-samples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fonts-limit", type=int, default=40)
    args = ap.parse_args()
    if args.output.exists():
        raise SystemExit("Output exists, choose new path")
    args.output.mkdir(parents=True)

    fonts = find_fonts(limit=args.fonts_limit)
    if not fonts:
        print("WARNING: no TTF/OTF fonts found, PIL default font will be used")
    np_rng = np.random.default_rng(args.seed)

    images = []
    labels = []
    for i in range(args.num_samples):
        local = random.Random(args.seed + i)
        canvas, text, kind, font_path = make_sample(local, np_rng, fonts)
        images.append(canvas)
        labels.append({"id": f"synth:{i:06d}", "field": kind, "text": text, "split": "train", "group": f"synth_{kind}", "status": "synthetic"})
        if (i + 1) % 1000 == 0:
            print(f"generated {i+1}/{args.num_samples}", flush=True)

    images_np = np.stack(images).astype(np.uint8)
    np.savez_compressed(args.output / "images.npz", images=images_np)
    (args.output / "labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    snap = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in labels)
    (args.output / "annotations_snapshot.jsonl").write_bytes(snap.encode("utf-8"))
    dataset = {
        "dataset": str((args.output / "annotations_snapshot.jsonl").resolve()),
        "dataset_sha256": hashlib.sha256(snap.encode("utf-8")).hexdigest(),
        "count": len(labels),
        "splits": {"train": len(labels), "validation": 0, "test": 0},
        "statuses": {"synthetic": len(labels)},
        "preprocessing": "oge_checker.recognize.recognizer_canvas; BGR grayscale; 3x48x320 uint8; aspect-preserving; white right padding=255; normalize at model input as x/127.5-1",
        "synthetic": True,
        "seed": args.seed,
        "fonts_used": [str(p) for p in fonts],
    }
    (args.output / "dataset.json").write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "meta.json").write_text(json.dumps({
        "count": len(labels),
        "seed": args.seed,
        "fonts_used": [str(path) for path in fonts],
        "fields": dict(Counter(row["field"] for row in labels)),
        "samples": [dict(id=row["id"], text=row["text"], field=row["field"]) for row in labels],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"count": len(labels), "fonts": len(fonts), "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
