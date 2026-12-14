"""Run the original FGReact pretraining or fine-tuning code."""

import argparse
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pretrain", "finetune"))
    stage = parser.parse_args(argv[:1]).stage
    if stage == "pretrain":
        from ._training.pretrain import main as run
    else:
        from ._training.finetune import main as run
    run(argv[1:])


if __name__ == "__main__":
    main()
