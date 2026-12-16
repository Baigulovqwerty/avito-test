"""Joint selection of a verbatim buyer price or NONE. See README.md."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

import baseline as b

MARKERS = ["[BUYER]", "[SELLER]", "[PRICE]", "[/PRICE]"]


def annotate(row):
    parts, spans = [row["vertical"]], []
    for message in json.loads(row["payload"]):
        raw = message["text"]
        text = b.MASK.sub(lambda m: " " * len(m[0]), raw).replace("İ", "i").lower()
        parts.append("[SELLER]" if message["side"] else "[BUYER]")
        start = 0
        if not message["side"]:
            for m in b.PRICE.finditer(text):
                spans.append(raw[m.start() : m.end()])
                parts.extend([text[start : m.start()], "[PRICE]", m[0], "[/PRICE]"])
                start = m.end()
        parts.append(text[start:])
    return " ".join(" ".join(parts).split()), spans


def prepare(split, tokenizer, limit, fallback=None, cascade=False):
    rows, examples, counts = [], [], Counter()
    marker = tokenizer.convert_tokens_to_ids("[PRICE]")
    features = b.load(split) if fallback is not None else None
    with (b.DATA / f"{split}.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            text, spans = annotate(row)
            gold = row.get("target")
            item = dict(
                id=row["chat_id"],
                vertical=row["vertical"],
                gold=gold,
                prices=["NONE"] + spans,
                pred="NONE",
            )
            rows.append(item)
            if features is not None:
                cid, _, _, cs = next(features)
                assert cid == item["id"] and spans == [p for p, _ in cs]
            if not spans:
                counts["empty"] += 1
                continue
            if split == "train" and gold not in item["prices"]:
                counts["unavailable"] += 1
                continue
            ids = tokenizer(text, truncation=False, verbose=False)["input_ids"]
            positions = [0] + [i for i, token in enumerate(ids) if token == marker]
            assert len(positions) == len(item["prices"]) and ids[0] == tokenizer.cls_token_id
            if len(ids) > limit or (cascade and len(spans) == 1):
                counts["long" if len(ids) > limit else "single"] += 1
                if fallback is not None:
                    item["pred"] = b.predict(fallback, cs)
                continue
            item.update(ids=ids, positions=positions)
            examples.append(item)
    print(split, "rows", len(rows), "encoder", len(examples), dict(counts), flush=True)
    return rows, examples


class Selector(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.config.hidden_size, 2)

    def forward(self, batch, pad):
        device = self.head.weight.device
        width = max(len(x["ids"]) for x in batch)
        n = max(len(x["positions"]) for x in batch)

        def padded(key, size, fill):
            return torch.tensor(
                [x[key] + [fill] * (size - len(x[key])) for x in batch], device=device
            )

        ids = padded("ids", width, pad)
        pos = padded("positions", n, -1)
        hidden = self.encoder(input_ids=ids, attention_mask=ids.ne(pad)).last_hidden_state
        states = hidden[torch.arange(len(batch), device=device)[:, None], pos.clamp_min(0)]
        scores = self.head(states)
        logits = torch.cat([scores[:, :1, 0], scores[:, 1:, 1]], dim=1)
        return logits.masked_fill(pos < 0, -torch.inf)


def loss_for(logits, batch):
    # Marginalize over all occurrences with exactly the gold spelling.
    mask = torch.zeros_like(logits, dtype=torch.bool, device="cpu")
    for i, x in enumerate(batch):
        for j, p in enumerate(x["prices"]):
            mask[i, j] = p == x["gold"]
    gold = logits.masked_fill(~mask.to(logits.device), -torch.inf)
    return (logits.logsumexp(1) - gold.logsumexp(1)).mean()


def choose(prices, probabilities):
    total = defaultdict(float)
    for p, prob in zip(prices, probabilities):
        total[p] += prob
    return max(total, key=total.get)


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.add_tokens(MARKERS, special_tokens=True)
    encoder = AutoModel.from_pretrained(args.model)
    encoder.resize_token_embeddings(len(tok))
    limit = min(args.max_length, encoder.config.max_position_embeddings, tok.model_max_length)
    _, examples = prepare("train", tok, limit)
    if not examples:
        raise ValueError("No training examples fit max_length")
    model = Selector(encoder).to(args.device).train()
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder.parameters(), "lr": args.lr},
            {"params": model.head.parameters(), "lr": args.head_lr},
        ]
    )
    for epoch in range(args.epochs):
        random.shuffle(examples)
        running = 0.0
        for i in range(0, len(examples), args.batch_size):
            batch = examples[i : i + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(model(batch, tok.pad_token_id), batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            running += loss.item() * len(batch)
            if i % (100 * args.batch_size) == 0 or i + len(batch) == len(examples):
                print(
                    f"epoch {epoch + 1} rows {i + len(batch)} loss {running / (i + len(batch)):.4f}",
                    flush=True,
                )
    path = args.checkpoint
    path.mkdir(parents=True, exist_ok=True)
    encoder.save_pretrained(path)
    tok.save_pretrained(path)
    torch.save(model.head.state_dict(), path / "selector.pt")
    (path / "settings.json").write_text(
        json.dumps({**vars(args), "max_length": limit}, default=str, indent=2), encoding="utf8"
    )
    weights = b.train(b.load("train"))
    (path / "baseline.json").write_text(json.dumps(dict(weights)), encoding="utf8")


def metrics(rows):
    f1 = []
    for vertical in sorted({x["vertical"] for x in rows}):
        group = [x for x in rows if x["vertical"] == vertical]
        p = sum(x["pred"] != "NONE" for x in group)
        t = sum(x["gold"] != "NONE" for x in group)
        c = sum(x["pred"] == x["gold"] != "NONE" for x in group)
        f1.append(2 * c / max(p + t, 1))
        print(
            f"{vertical} P={p} T={t} C={c} precision={c / max(p, 1):.4f} "
            f"recall={c / max(t, 1):.4f} F1={f1[-1]:.4f}"
        )
    print(f"Macro-F1 {sum(f1) / len(f1):.6f}")


@torch.inference_mode()
def infer(args):
    path = args.checkpoint
    tok = AutoTokenizer.from_pretrained(path)
    model = Selector(AutoModel.from_pretrained(path))
    model.head.load_state_dict(
        torch.load(path / "selector.pt", map_location="cpu", weights_only=True)
    )
    model.to(args.device).eval()
    limit = json.loads((path / "settings.json").read_text(encoding="utf8"))["max_length"]
    fallback = defaultdict(float, json.loads((path / "baseline.json").read_text(encoding="utf8")))
    rows, examples = prepare(args.command, tok, limit, fallback, args.cascade)
    examples.sort(key=lambda x: len(x["ids"]))
    for i in range(0, len(examples), args.batch_size):
        batch = examples[i : i + args.batch_size]
        probs = model(batch, tok.pad_token_id).softmax(1).tolist()
        for x, scores in zip(batch, probs):
            x["pred"] = choose(x["prices"], scores)
    if args.command == "val":
        metrics(rows)
    assert len({x["id"] for x in rows}) == len(rows)
    assert all(x["pred"] and x["pred"] in x["prices"] for x in rows)
    name = "answer" if args.command == "test" else "val"
    output = f"{name}_{'cascade' if args.cascade else 'decision'}.csv"
    with open(output, "w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows((x["id"], x["pred"]) for x in rows)
    print(output, len(rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "val", "test"])
    parser.add_argument("--checkpoint", type=Path, default=Path("decision_ckpt"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model", default="cointegrated/rubert-tiny2")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=2e-4)
    parser.add_argument("--cascade", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.max_length) < 1:
        parser.error("epochs, batch-size and max-length must be positive")
    if args.command == "train" and args.cascade:
        parser.error("--cascade applies to val and test only")
    print("device", args.device, flush=True)
    (train if args.command == "train" else infer)(args)


if __name__ == "__main__":
    main()
