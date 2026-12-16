"""Train the selector, evaluate on val and produce the Stepik submission."""

import subprocess
import sys
from pathlib import Path


def run(*args):
    subprocess.run([sys.executable, *args], check=True)


def main():
    for split in ("train", "val", "test"):
        file = Path("Данные_для_кандидатов") / f"{split}.csv"
        if not file.is_file():
            raise FileNotFoundError(file)
    run("decision.py", "train", *sys.argv[1:])
    run("hard_cases.py")
    run("finetune_hard.py")


if __name__ == "__main__":
    main()
