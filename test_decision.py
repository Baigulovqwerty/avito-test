"""Offline CPU smoke test with a random miniature BERT and synthetic chats."""

import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import BertConfig, BertModel, BertTokenizer

import decision as d
import hard_cases
import finetune_hard


class DecisionTest(unittest.TestCase):
    def test_repeated_price(self):
        x = [{"prices": ["NONE", "50", "50"], "gold": "50"}]
        probs = torch.tensor([[0.4, 0.3, 0.3]])
        self.assertEqual(d.choose(x[0]["prices"], probs[0].tolist()), "50")
        torch.testing.assert_close(d.loss_for(probs.log(), x), -torch.tensor(0.6).log())

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(d.b, "DATA", Path(folder)):
            prev = os.getcwd()
            try:
                os.chdir(folder)
                self.run_pipeline()
            finally:
                os.chdir(prev)

    def run_pipeline(self):
        words = "[PAD] [UNK] [CLS] [SEP] [MASK] за 50 100".split()
        BertTokenizer(vocab={w: i for i, w in enumerate(words)}).save_pretrained("tiny")
        BertModel(
            BertConfig(
                vocab_size=len(words),
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=32,
            )
        ).save_pretrained("tiny")
        cases = [
            ("За 12,5К заберу?", "12,5К"),
            ("50 или 100", "100"),
            ("<PERSON_NAME-#0>", "NONE"),
            ("50 50", "50"),
            ("Встреча в 10", "NONE"),
            ("слово " * 100 + "100", "100"),
        ]
        for split in ("train", "val", "test"):
            with open(split + ".csv", "w", encoding="utf8", newline="") as file:
                writer = csv.writer(file)
                fields = ["chat_id", "vertical", "payload", "target"]
                writer.writerow(fields[:3] if split == "test" else fields)
                for i, (text, gold) in enumerate(cases):
                    payload = json.dumps(
                        [dict(side=True, text="За 900"), dict(side=False, text=text)]
                    )
                    row = [f"{i:03}", "Goods", payload, gold]
                    writer.writerow(row[:3] if split == "test" else row)
                    _, spans = d.annotate(dict(vertical="Goods", payload=payload))
                    self.assertNotIn("900", spans)
                    if gold != "NONE":
                        self.assertIn(gold, spans)
        for cmd in [
            "train --model tiny --epochs 1 --max-length 48",
            "val",
            "test",
            "test --cascade",
        ]:
            with patch("sys.argv", ["decision.py", *cmd.split(), "--device", "cpu"]):
                d.main()
        Path("hard_train.json").write_text(json.dumps(hard_cases.mine()))
        finetune_hard.run()
        self.assertEqual(
            Path("answer.csv").read_bytes(), Path("decision_hard/test.csv").read_bytes()
        )
        for file in ("answer.csv", "val_decision.csv", "answer_decision.csv", "answer_cascade.csv"):
            with open(file, encoding="utf8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["chat_id"] for r in rows], [f"{i:03}" for i in range(len(cases))])
            self.assertEqual(rows[2]["target_price"], "NONE")


if __name__ == "__main__":
    unittest.main()
