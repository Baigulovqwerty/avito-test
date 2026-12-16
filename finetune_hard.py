"""Run after hard_cases.py. Continue the original model with matched step budgets."""

import argparse
import csv
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import torch
import decision as d

SRC = Path("decision_ckpt")
BATCH = 32


def evaluate(model, tok, rows, examples, path, split):
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(examples), BATCH):
            batch = examples[i : i + BATCH]
            probs = model(batch, tok.pad_token_id).softmax(1).tolist()
            for x, p in zip(batch, probs):
                x["pred"] = d.choose(x["prices"], p)
    if split == "val":
        d.metrics(rows)
    assert all(x["pred"] in x["prices"] for x in rows)
    assert len({x["id"] for x in rows}) == len(rows)
    with (path / (split + ".csv")).open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["chat_id", "target_price"])
        w.writerows((x["id"], x["pred"]) for x in rows)


def run(control=False):
    tok = d.AutoTokenizer.from_pretrained(SRC)
    settings = json.loads((SRC / "settings.json").read_text())
    limit = settings["max_length"]
    train, examples = d.prepare("train", tok, limit)
    cases = json.loads(Path("hard_train.json").read_text())
    for x, c in zip(train, cases, strict=True):
        assert c["id"] == x["id"]
        x.update(c)
    fallback = Counter(json.loads((SRC / "baseline.json").read_text()))
    val = d.prepare("val", tok, limit, fallback)
    test = d.prepare("test", tok, limit, fallback)
    print("eligible", Counter((x["group"], x["error"]) for x in examples))
    for name in ["hard", "control"] if control else ["hard"]:
        path = Path("decision_" + name)
        path.mkdir(exist_ok=True)
        torch.manual_seed(42)
        rng = random.Random(42)
        model = d.Selector(d.AutoModel.from_pretrained(SRC))
        model.head.load_state_dict(
            torch.load(SRC / "selector.pt", map_location="cpu", weights_only=True)
        )
        model.to(settings["device"]).train()
        optim = torch.optim.AdamW(
            [
                dict(params=model.encoder.parameters(), lr=6e-6),
                dict(params=model.head.parameters(), lr=6e-5),
            ]
        )
        # Every original example is seen once. Additional draws target difficult cases.
        extra = []
        for x in examples:
            n = {"reverse": 3, "context": 1, "other": 0}[x["group"]] + int(x["error"])
            extra.extend([x] * n)
        if name == "control":
            extra = (
                rng.sample(examples, len(extra))
                if len(extra) <= len(examples)
                else rng.choices(examples, k=len(extra))
            )
        batches = examples + extra
        print(name, len(batches), Counter(x["group"] for x in batches))
        rng.shuffle(batches)
        for i in range(0, len(batches), BATCH):
            batch = batches[i : i + BATCH]
            optim.zero_grad(set_to_none=True)
            loss = d.loss_for(model(batch, tok.pad_token_id), batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()
            if i % 3200 == 0:
                print(name, i, "batch loss", loss.item())
        model.encoder.save_pretrained(path)
        tok.save_pretrained(path)
        torch.save(model.head.state_dict(), path / "selector.pt")
        shutil.copyfile(SRC / "baseline.json", path / "baseline.json")
        settings.update(
            stage=name,
            source=str(SRC),
            lr=6e-6,
            head_lr=6e-5,
            epochs=1,
            seed=42,
            batch_size=BATCH,
            draws=len(batches),
        )
        (path / "settings.json").write_text(json.dumps(settings, indent=2))
        evaluate(model, tok, *val, path, "val")
        evaluate(model, tok, *test, path, "test")
        if name == "hard":
            shutil.copyfile(path / "test.csv", "answer.csv")
            print("Saved answer.csv")
        del model, optim, loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", action="store_true", help="Also train a random replay control")
    run(parser.parse_args().control)
