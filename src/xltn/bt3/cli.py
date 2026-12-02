"""Exam-day commands for the BT3 vowel recognizer."""
import argparse
from . import cv, inference


def main():
    parser = argparse.ArgumentParser(prog="python -m xltn.bt3.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    cross = commands.add_parser("cv", help="compare 27 settings across five speaker folds")
    cross.add_argument("--config", required=True)
    cross.add_argument("--output", required=True)
    fit = commands.add_parser("fit", help="refit the CV winner on all training speakers")
    fit.add_argument("--selection", required=True)
    fit.add_argument("--output", required=True)
    predict = commands.add_parser("predict", help="recognize recordings from a manifest")
    predict.add_argument("--model", required=True)
    predict.add_argument("--manifest", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--allow-official-test", action="store_true")
    args = parser.parse_args()
    if args.command == "cv":
        summaries, winner = cv.run(args.config, args.output)
        if winner is None:
            parser.exit(1, "No eligible setting. Inspect summary.csv.\n")
    elif args.command == "fit":
        inference.fit(args.selection, args.output)
    else:
        inference.predict(args.model, args.manifest, args.output, args.allow_official_test)


if __name__ == "__main__":
    main()
