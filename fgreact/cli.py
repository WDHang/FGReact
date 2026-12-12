"""Command-line applications for FGReact."""

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="FGReact: EC3 prediction, embeddings, fragmentation and attention")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fragment", "predict", "embed"):
        command = commands.add_parser(name)
        source = command.add_mutually_exclusive_group(required=True)
        source.add_argument("--reaction")
        source.add_argument("--input", type=Path, help="CSV with reaction_id and reaction_smiles columns")
        command.add_argument("--output", required=True, type=Path)
        if name != "fragment":
            command.add_argument("--model", required=True, type=Path)
            command.add_argument("--device", default="cpu")
            command.add_argument("--batch-size", type=int, default=16)
        if name == "predict":
            command.add_argument("--cts-average", action="store_true")
        if name == "embed":
            command.add_argument("--pooling", choices=("pooler", "cls", "mean"), default="pooler")
            command.add_argument("--original-only", action="store_true")
            command.add_argument("--normalize", action="store_true")
    attention = commands.add_parser("attention", help="Plot attention for one reaction")
    attention.add_argument("--reaction", required=True)
    attention.add_argument("--model", required=True, type=Path)
    attention.add_argument("--output", required=True, type=Path, help="Figure path, such as attention.png")
    attention.add_argument("--device", default="cpu")

    args = parser.parse_args()
    if args.command == "attention":
        from .inference import FGReact

        FGReact(args.model, device=args.device).plot_attention(args.reaction, args.output)
        return
    if args.reaction is not None:
        rows = [dict(reaction_id="example", reaction_smiles=args.reaction)]
    else:
        with args.input.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not {"reaction_id", "reaction_smiles"}.issubset(reader.fieldnames or []):
                parser.error("Input CSV needs reaction_id and reaction_smiles columns")
            rows = list(reader)
    if not rows or len({row["reaction_id"] for row in rows}) != len(rows):
        parser.error("Input must be non-empty and reaction_id values must be unique")
    reactions = [row["reaction_smiles"] for row in rows]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "fragment":
        from .fragmentation import fragment_reaction
        records = [dict(reaction_id=row["reaction_id"], **fragment_reaction(row["reaction_smiles"])) for row in rows]
        args.output.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")
        return
    from .inference import FGReact, sha256
    model = FGReact(args.model, device=args.device)
    if args.command == "predict":
        predictions = model.predict(
            reactions, batch_size=args.batch_size, cts_average=args.cts_average
        )
        records = [
            dict(reaction_id=row["reaction_id"], reaction_smiles=row["reaction_smiles"], ec3=ec3)
            for row, ec3 in zip(rows, predictions)
        ]
        args.output.write_text(json.dumps(records, indent=2) + "\n")
    else:
        import numpy as np
        vectors = model.encode(reactions, batch_size=args.batch_size, pooling=args.pooling,
                               cts_average=not args.original_only, normalize=args.normalize)
        with args.output.open("wb") as handle:
            np.save(handle, vectors, allow_pickle=False)
        with args.output.with_suffix(".rows.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["reaction_id"])
            writer.writerows([[row["reaction_id"]] for row in rows])
    metadata = dict(command=args.command, input_rows=len(rows), model_sha256=sha256(args.model / "pytorch_model.bin"),
                    options={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()})
    args.output.with_suffix(args.output.suffix + ".metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
