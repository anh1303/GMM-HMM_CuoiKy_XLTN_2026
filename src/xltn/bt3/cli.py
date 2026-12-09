"""Train, run, and evaluate the BT3 vowel recognizer."""
import argparse
from . import cv, inference, report, rescore


def main():
    parser = argparse.ArgumentParser(prog="python -m xltn.bt3.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    cross = commands.add_parser("cv", help="compare 27 settings across five speaker folds")
    cross.add_argument("--config", required=True)
    cross.add_argument("--output", required=True)
    cross.add_argument("--center-c0", action="store_true",
                       help="subtract each D0 crop's mean static C0 before fold scaling")
    cross.add_argument("--vtlp", action="store_true", help="add training warps 0.95 and 1.05")
    cross.add_argument("--jobs", type=int, default=1, help="number of parallel fold workers")
    res = commands.add_parser("rescore", help="repeat CV scoring with a required final state")
    res.add_argument("--source-cv", required=True)
    res.add_argument("--output", required=True)
    fit = commands.add_parser("fit", help="refit the CV winner on all training speakers")
    fit.add_argument("--selection", required=True)
    fit.add_argument("--output", required=True)
    predict = commands.add_parser("predict", help="recognize recordings from a manifest")
    predict.add_argument("--model", required=True)
    predict.add_argument("--manifest", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--allow-official-test", action="store_true")
    predict.add_argument("--final-state", action="store_true",
                         help="require the last state when scoring an existing model")
    evaluate = commands.add_parser("evaluate", help="export accuracy and confusion from predictions")
    evaluate.add_argument("--predictions", required=True)
    evaluate.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command in ("cv", "rescore"):
        if args.command == "cv":
            summaries, winner = cv.run(args.config, args.output, center_c0=args.center_c0, vtlp=args.vtlp, jobs=args.jobs)
        else:
            summaries, winner = rescore.run(args.source_cv, args.output)
        report.grid_figures(args.output, summaries)
        if winner is None:
            parser.exit(1, "No eligible setting. Inspect summary.csv.\n")
    elif args.command == "fit":
        directory, histories = inference.fit(args.selection, args.output)
        report.training_curves(directory, histories)
    elif args.command == "evaluate":
        report.evaluate(args.predictions, args.output)
    else:
        inference.predict(args.model, args.manifest, args.output, args.allow_official_test,
                          final_state=args.final_state)


if __name__ == "__main__":
    main()
