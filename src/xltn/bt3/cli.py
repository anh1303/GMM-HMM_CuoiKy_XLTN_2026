"""Exam-day commands for the BT3 vowel recognizer."""
import argparse
from . import cv


def main():
    parser = argparse.ArgumentParser(prog="python -m xltn.bt3.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    cross = commands.add_parser("cv", help="compare 27 settings across five speaker folds")
    cross.add_argument("--config", required=True)
    cross.add_argument("--output", required=True)
    args = parser.parse_args()
    summaries, winner = cv.run(args.config, args.output)
    if winner is None:
        parser.exit(1, "No eligible setting. Inspect summary.csv.\n")


if __name__ == "__main__":
    main()
