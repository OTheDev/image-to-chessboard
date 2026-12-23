import argparse
import dataclasses
from pathlib import Path

from imagetochessboard import RUNS


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="imagetochessboard",
        description="Read chess positions from screenshots "
        "and photos of screens.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser(
        "prepare", help="download artwork and build the positions"
    )
    prepare.add_argument("--games", type=int, default=20_000)
    prepare.add_argument("--synthetic", type=int, default=40_000)

    from imagetochessboard.train import TrainConfig

    train = commands.add_parser(
        "train", help="train every network from scratch"
    )
    train.add_argument(
        "--name", default="main", help="run directory under runs/"
    )
    for field in dataclasses.fields(TrainConfig):
        flag = "--" + field.name.replace("_", "-")
        train.add_argument(flag, type=field.type, default=field.default)

    evaluate = commands.add_parser(
        "evaluate", help="end-to-end metrics on held-out data"
    )
    evaluate.add_argument("--name", default="main")
    evaluate.add_argument(
        "--scenes", type=int, default=1000, help="scenes per condition"
    )

    predict = commands.add_parser("predict", help="print the FEN for images")
    predict.add_argument("images", nargs="+", type=Path)
    predict.add_argument(
        "--weights", type=Path, help="a checkpoint other than the packaged one"
    )

    predict.add_argument(
        "--show", action="store_true", help="open a drawing of the position"
    )

    export = commands.add_parser(
        "export", help="install a run's weights into the package"
    )
    export.add_argument("--name", default="main")

    args = parser.parse_args()
    if args.command == "prepare":
        from imagetochessboard import assets, positions

        assets.download()
        print(positions.build(args.games, args.synthetic))
    elif args.command == "train":
        from imagetochessboard.train import train as run_training

        names = [field.name for field in dataclasses.fields(TrainConfig)]
        run_training(
            TrainConfig(**{name: getattr(args, name) for name in names}),
            RUNS / args.name,
        )
    elif args.command == "evaluate":
        from imagetochessboard.evaluate import evaluate as run_evaluation

        run_evaluation(RUNS / args.name, args.scenes)
    elif args.command == "predict":
        from imagetochessboard.predict import (
            PACKAGED_WEIGHTS,
            BoardReader,
            load_image,
        )
        from imagetochessboard.show import draw

        reader = BoardReader.load(args.weights or PACKAGED_WEIGHTS)
        for path in args.images:
            reading = reader.read([load_image(path)])[0]
            print(
                f"{path}\t{reading.fen}\tconfidence={reading.confidence:.3f}"
            )
            if args.show:
                draw(reading.fen, reading.white_bottom).show()
    elif args.command == "export":
        from imagetochessboard.predict import export as export_weights

        export_weights(RUNS / args.name / "model.pt")


if __name__ == "__main__":
    main()
