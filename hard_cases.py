"""Train-only mining via five-fold baseline predictions, grouped by payload."""

import csv
import hashlib
import json
import re
from collections import Counter

import baseline as b


def scenario(row):
    if row["vertical"] != "Services":
        return "other"
    msgs = json.loads(row["payload"])
    buyer = " ".join(m["text"] for m in msgs if not m["side"]).lower()
    seller = " ".join(m["text"] for m in msgs if m["side"]).lower()
    if re.search(
        r"выкуп|скуп|продам|продать|продаю|прода[нл]|забер[её]те|купите|возьм[её]те|отдам|готов[аы]? отдать|на запчасти",
        buyer,
    ) or re.search(
        r"выкуп|скуп|сколько хотите|готов[ыа]? (?:купить|забрать|взять)|пробег|удач[ина].{0,5}продаж",
        seller,
    ):
        return "reverse"
    if re.search(
        r"предложили|предлагают|наш[её]л|договорились|заказал|у других|дорог|бюджет|уложит|располагаю|за час|за штуку",
        buyer,
    ):
        return "context"
    return "other"


def mine():
    data = list(b.load("train"))
    with (b.DATA / "train.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    folds = [int(hashlib.sha256(r["payload"].encode()).hexdigest(), 16) % 5 for r in rows]
    predictions = [None] * len(rows)
    for fold in range(5):
        weights = b.train(d for d, k in zip(data, folds) if k != fold)
        for i, k in enumerate(folds):
            if k == fold:
                predictions[i] = b.predict(weights, data[i][3])
    cases = []
    for row, pred in zip(rows, predictions):
        cases.append(dict(id=row["chat_id"], group=scenario(row), error=pred != row["target"]))
    print(Counter((x["group"], x["error"], r["target"] != "NONE") for x, r in zip(cases, rows)))
    return cases


if __name__ == "__main__":
    with open("hard_train.json", "w") as f:
        json.dump(mine(), f)
