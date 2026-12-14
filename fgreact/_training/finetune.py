#!/usr/bin/env python3
import argparse
import os

import pandas as pd
import sklearn.metrics
import torch


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Fine-tune FGReact for EC3 classification.")
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--data-pkl", help="EnzymeMap split in the original pickle format")
    data.add_argument("--data-csv", default="data/fgreact_enzymemap.csv", help="EnzymeMap split in CSV format")
    parser.add_argument("--model-path", default="fgreact/models/pretrained")
    parser.add_argument("--output-dir", default="outputs/fine_tuning")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Default to CUDA when available")
    parser.add_argument("--smiles-column", default="rxn_smiles")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--classifier-learning-rate", type=float, default=2e-5)
    parser.add_argument("--atom-feature-learning-rate", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--num-labels", type=int, default=186)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--max-atom-idx", type=int, default=560)
    parser.add_argument("--max-distance", type=int, default=360)
    parser.add_argument("--limit-rows", type=int, default=0)
    return parser.parse_args(argv)


def f1_multiclass(labels, preds):
    return sklearn.metrics.f1_score(labels, preds, average="weighted")


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    from .models import SmilesClassificationModelWithAtomIndexAndTokenExchange

    if args.data_pkl:
        df = pd.read_pickle(args.data_pkl)
    else:
        # The public CSV preserves the original rows, labels and split order.
        df = pd.read_csv(args.data_csv).rename(columns={"reaction_smiles": "rxn_smiles", "label_id": "labels"})
        df["split"] = df["split"].replace({"validation": "val"})
    if args.limit_rows:
        df = df.head(args.limit_rows)
    if args.smiles_column not in df.columns:
        raise KeyError(f"SMILES column not found: {args.smiles_column}")

    train_df = df.loc[df["split"] == "train"]
    eval_df = df[[args.smiles_column, "labels"]].loc[df["split"] == "val"]
    eval_df.columns = ["text", "labels"]
    final_train_df = pd.DataFrame({"text": train_df[args.smiles_column].values.tolist(), "labels": train_df.labels.values.tolist()}).sample(frac=1.0, random_state=args.seed)

    model_args = {
        "wandb_project": None,
        "num_train_epochs": args.epochs,
        "max_steps": -1,
        "overwrite_output_dir": True,
        "learning_rate": args.learning_rate,
        "classifier_learning_rate": args.classifier_learning_rate,
        "atom_feature_learning_rate": args.atom_feature_learning_rate,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "regression": False,
        "num_labels": args.num_labels,
        "fp16": False,
        "evaluate_during_training": True,
        "manual_seed": args.seed,
        "max_seq_length": args.max_seq_length,
        "train_batch_size": args.batch_size,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "best_model_metric": "acc",
        "best_model_metric_greater_is_better": True,
        "output_dir": args.output_dir,
        "thread_count": 4,
        "save_model_every_epoch": True,
    }
    model = SmilesClassificationModelWithAtomIndexAndTokenExchange(
        "bert", args.model_path, max_atom_idx=args.max_atom_idx, max_distance=args.max_distance,
        num_labels=args.num_labels, args=model_args,
        use_cuda=torch.cuda.is_available() if args.device is None else args.device == "cuda"
    )
    # Guard against future source drift.
    model.model.DOT_TOKEN_ID = model.tokenizer.convert_tokens_to_ids(".")
    model.model.ARROW_TOKEN_ID = model.tokenizer.convert_tokens_to_ids(">>")
    print({"DOT_TOKEN_ID": model.model.DOT_TOKEN_ID, "ARROW_TOKEN_ID": model.model.ARROW_TOKEN_ID})
    if model.model.DOT_TOKEN_ID != 20 or model.model.ARROW_TOKEN_ID != 62:
        raise RuntimeError("Unexpected CTS token ids for current vocab")

    metrics = {"acc": sklearn.metrics.accuracy_score, "mcc": sklearn.metrics.matthews_corrcoef, "f1": f1_multiclass}
    model.train_model(final_train_df, eval_df=eval_df, **metrics)
    result, _, _ = model.eval_model(eval_df, **metrics)
    print(result)


if __name__ == "__main__":
    main()
