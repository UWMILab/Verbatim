"""Read printed words in the restored images with PP-OCRv6 and compare them with the true text.

NED is one minus the edit distance over the longer length. ACC is 1 only if every letter and digit
is right. The words of data_index/text_words.csv are read in <group>.png. With --edits, those of
text_edits.csv are read in <id>__<condition>.png and compared with what the reference shows.
"""

import argparse
import csv
import sys
from itertools import groupby
from pathlib import Path
from statistics import fmean

import cv2
import numpy as np
import torch
from index import read_table
from PIL import Image

READER = "PaddlePaddle/PP-OCRv6_medium_rec_safetensors"
TRUTH = {"kept": "word", "replaced": "replaced", "hidden": "hidden"}  # columns of text_edits.csv


def crop(image, quad):
    """Cut out a word and make it upright."""
    a, b, c, d = quad
    w = int(max(np.linalg.norm(a - b), np.linalg.norm(d - c)))
    h = int(max(np.linalg.norm(a - d), np.linalg.norm(b - c)))
    M = cv2.getPerspectiveTransform(quad, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    word = cv2.warpPerspective(
        image, M, (w, h), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC
    )
    return np.ascontiguousarray(np.rot90(word) if h > 1.5 * w else word)


class Reader:
    def __init__(self, name):
        from transformers import AutoImageProcessor, PPOCRV6SmallRecForTextRecognition

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(name)
        self.model = PPOCRV6SmallRecForTextRecognition.from_pretrained(name).eval().to(self.device)

    @torch.inference_mode()
    def __call__(self, word):
        x = self.processor(images=Image.fromarray(word), return_tensors="pt")["pixel_values"]
        ids = self.model(pixel_values=x.to(self.device)).last_hidden_state[0].argmax(-1).tolist()
        return "".join(self.processor.character_list[i] for i, _ in groupby(ids) if i)


def normalize(text):
    return "".join(c for c in text.upper() if c.isascii() and c.isalnum())


def edit_distance(a, b):
    row = list(range(len(a) + 1))
    for c in b:
        new = [row[0] + 1]
        for i, d in enumerate(a):
            new.append(min(new[-1] + 1, row[i + 1] + 1, row[i] + (c != d)))
        row = new
    return row[-1]


def word_scores(text, truth):
    text, truth = normalize(text), normalize(truth)
    ned = 1 - edit_distance(text, truth) / max(len(text), len(truth), 1)
    return {"ned": ned, "acc": float(text == truth)}


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("results", type=Path, help="folder of restored PNG files")
    p.add_argument("--edits", choices=TRUTH, help="condition of the character edits")
    p.add_argument("--reader", default=READER, help="PP-OCRv6 folder or model id")
    args = p.parse_args()

    if args.edits:
        rows = read_table("text_edits.csv")
        words = [(f"{r['id']}__{args.edits}", r[TRUTH[args.edits]], r) for r in rows]
    else:
        words = [(r["group"], r["text"], r) for r in read_table("text_words.csv")]
    words = [w for w in words if (args.results / f"{w[0]}.png").exists()]

    read = Reader(args.reader)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("name", "text", "read", "ned", "acc"))
    scores = []
    for name, truth, r in words:
        quad = np.float32([[r[f"x{i}"], r[f"y{i}"]] for i in (1, 2, 3, 4)])
        with Image.open(args.results / f"{name}.png") as im:
            text = read(crop(np.asarray(im.convert("RGB")), quad))
        s = word_scores(text, truth)
        scores.append(s)
        out.writerow((name, truth, text, f"{s['ned']:.4f}", int(s["acc"])))
    ned, acc = (100 * fmean(s[m] for s in scores) for m in ("ned", "acc"))
    print(f"{len(scores)} words  NED {ned:.1f}  ACC {acc:.1f}")


if __name__ == "__main__":
    main()
