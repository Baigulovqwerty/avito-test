"""Run with python3 baseline.py. Uses only the standard library."""

import csv
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

DATA = Path("Данные_для_кандидатов")
NUMBER = r"\d+(?:[.,]\d+|[ \u00a0]\d{3}(?!\d))*"
SCALE = r"тыс(?:яч[аиу]?)?|тыщ[аиу]?|млн|миллион(?:а|ов)?|мил|мл|лям(?:а|ов)?|[ткk]|тр"
RUB = r"руб(?:лей|ля|ль)?|р"
PRICE = re.compile(
    rf"{NUMBER}(?:[ \u00a0]*(?:{SCALE})(?![а-яёa-z]))?"
    rf"(?:\.?[ \u00a0]*(?:[₽$]|(?:{RUB})(?![а-яёa-z])))?"
    r"|\b(?:миллион|лям|тысячу|сотку|полтинник)\b",
    re.I,
)
MASK = re.compile(r"<[A-Z_0-9#-]+>|\\u[0-9A-Fa-f]{4}")


def features(text, match, vertical, index, count, previous):
    left, right = text[: match.start()].strip(), text[match.end() :].strip()
    price = match[0]
    digits = re.sub(r"\D", "", price)
    shape = re.sub(r"\d+", "N", price).replace("\xa0", " ")
    size = str(len(digits))
    yield from (
        "bias",
        vertical,
        "shape=" + shape,
        "digits=" + size,
        vertical + size,
        "zeros=" + str(len(digits) - len(digits.rstrip("0"))),
        "len=" + str(len(text) // 20),
        "pos=" + str(min(index, 2)),
        "count=" + str(min(count, 3)),
    )
    if index == count - 1:
        yield "last"
    if digits and 1900 <= int(digits[:5]) <= 2030:
        yield "year"
    if len(digits) <= 2:
        yield "small=" + digits
    if not left and not right.strip("?.! "):
        yield "alone"
    for side, part in [("L", left[::-1]), ("R", right)]:
        for n in (1, 3, 5, 8, 12):
            yield side + part[:n]
        for i, word in enumerate(re.findall(r"[а-яёa-z]+|\d+", part)[:6]):
            word = word[::-1] if side == "L" else word
            yield side + "word=" + word[:5]
            if i == 0:
                yield side + "near=" + word
                yield side + size + "=" + word[:4]
    for word in sorted(set(re.findall("[а-яё]{3,}", previous)[:12])):
        yield "prev=" + word[:5]


def load(split):
    with (DATA / f"{split}.csv").open(encoding="utf8") as file:
        for row in csv.DictReader(file):
            candidates = []
            previous = ""
            for msg in json.loads(row["payload"]):
                raw = msg["text"]
                text = MASK.sub(lambda m: " " * len(m[0]), raw).replace("İ", "i").lower()
                if not msg["side"]:
                    matches = list(PRICE.finditer(text))
                    for i, m in enumerate(matches):
                        span = raw[m.start() : m.end()]
                        x = tuple(features(text, m, row["vertical"], i, len(matches), previous))
                        candidates.append((span, x))
                previous = text
            yield row["chat_id"], row["vertical"], row.get("target"), candidates


def train(rows):
    # Softmax over occurrences plus NONE (fixed score 0).
    # Sum probability over identical occurrences of the gold text.
    weights = defaultdict(float)
    rng = random.Random(42)
    examples = [
        (gold, cs)
        for _, _, gold, cs in rows
        if cs and (gold == "NONE" or any(p == gold for p, _ in cs))
    ]
    for epoch in range(10):
        rng.shuffle(examples)
        for gold, cs in examples:
            scores = [math.exp(sum(map(weights.__getitem__, x))) for _, x in cs]
            total = 1 + sum(scores)
            correct = sum(s for (p, _), s in zip(cs, scores) if p == gold)
            for (p, x), s in zip(cs, scores):
                delta = (s / correct if p == gold else 0) - s / total
                step = 0.045 * delta / (1 + epoch / 3)
                for f in x:
                    weights[f] += step
    return weights


def predict(weights, cs):
    scores = defaultdict(float)
    scores["NONE"] = 1
    for p, x in cs:
        scores[p] += math.exp(sum(weights.get(f, 0) for f in x))
    return max(scores, key=scores.get)


def evaluate(weights):
    stats = defaultdict(lambda: [0] * 5)
    for _, v, gold, cs in load("val"):
        pred = predict(weights, cs)
        a = stats[v]
        a[0] += pred != "NONE"
        a[1] += gold != "NONE"
        a[2] += pred == gold != "NONE"
        a[3] += any(p == gold for p, _ in cs)
        a[4] += pred != gold and "NONE" not in (gold, pred)
    macro = 0
    print("vertical P T C covered wrong_span precision recall F1")
    for v, (p, t, c, covered, wrong) in sorted(stats.items()):
        f1 = 2 * c / (p + t)
        macro += f1 / len(stats)
        print(v, p, t, c, covered, wrong, f"{c / max(p, 1):.4f} {c / t:.4f} {f1:.4f}")
    print(f"Macro-F1 {macro:.6f}")


if __name__ == "__main__":
    model = train(load("train"))
    evaluate(model)
    with open("answer_baseline.csv", "w", newline="", encoding="utf8") as file:
        writer = csv.writer(file)
        writer.writerow(["chat_id", "target_price"])
        for chat_id, _, _, candidates in load("test"):
            writer.writerow([chat_id, predict(model, candidates)])
