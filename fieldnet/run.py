import argparse
from pathlib import Path
import subprocess
import sys

from data import SHEETS, TEST

HERE = Path(__file__).resolve().parent


def run(*args):
    subprocess.run([sys.executable, *args], cwd=HERE, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not (HERE / "field61.pt").is_file():
        run("data.py")
        run(
            "train.py",
            "--rich",
            "--steps",
            "5000",
            "--seed",
            "61",
            "--name",
            "field61",
            "--device",
            args.device,
        )
    run("verify.py")
    predict = ("predict.py", "field61", "--device", args.device)
    adapt = ("--adapt", "320", "--void-weight", "0.60", "--save")
    for rep, folder in enumerate(("rich_test", "rich_r1", "rich_r2")):
        pair = f"pair{rep}"
        run(*predict, *adapt, "--rep", str(rep), "--out", folder)
        run("eval/score.py", folder, "--repeat", str(rep))
        run("project.py", folder, pair, "--rep", str(rep), "--strength", "2", "--pair")
        run("eval/score.py", pair, "--repeat", str(rep))
    run(*predict, "--out", "frozen", "--cases", *TEST)
    run("eval/score.py", "frozen")
    run("aggregate_field.py")
    run(*predict, *adapt, "--out", "sheets", "--cases", *SHEETS)
    run("project.py", "sheets", "sheets_pair", "--strength", "2", "--pair")
    run("sheets_eval.py")


if __name__ == "__main__":
    main()
