import argparse
import os
from .models import SmilesLanguageModelingModelWithAtomIndex



def build_config():
    return {
        "architectures": ["BertForMaskedLM"],
        "attention_probs_dropout_prob": 0.1,
        "hidden_act": "gelu",
        "hidden_dropout_prob": 0.1,
        "hidden_size": 512,
        "initializer_range": 0.02,
        "intermediate_size": 512,
        "layer_norm_eps": 1e-12,
        "max_position_embeddings": 512,
        "model_type": "bert",
        "num_attention_heads": 4,
        "num_hidden_layers": 12,
        "pad_token_id": 0,
        "type_vocab_size": 2,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train FGReact MLM with synchronized structural masking."
    )
    parser.add_argument(
        "--train-file",
        default="data/uspto_train.txt",
    )
    parser.add_argument(
        "--eval-file",
        default="data/uspto_validation.txt",
    )
    parser.add_argument(
        "--vocab-path",
        default="fgreact/models/pretrained/vocab.txt",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/pretraining",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--mlm-probability", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-atom-idx", type=int, default=560)
    parser.add_argument("--max-distance", type=int, default=360)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--fp16", action="store_true", help="Use mixed precision on CUDA (default).")
    precision.add_argument("--no-fp16", dest="fp16", action="store_false", help="Use FP32 on CUDA.")
    parser.set_defaults(fp16=True)
    parser.add_argument("--no-cache", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    cli_args = parse_args(argv)
    use_cuda = cli_args.device == "cuda"
    os.makedirs(cli_args.output_dir, exist_ok=True)

    model_args = {
        "config": build_config(),
        "vocab_path": cli_args.vocab_path,
        "train_batch_size": cli_args.batch_size,
        "manual_seed": cli_args.seed,
        "fp16": use_cuda and cli_args.fp16,
        "num_train_epochs": cli_args.epochs,
        "max_seq_length": cli_args.max_seq_length,
        "evaluate_during_training": True,
        "overwrite_output_dir": True,
        "output_dir": cli_args.output_dir,
        "best_model_dir": os.path.join(cli_args.output_dir, "best_model"),
        "learning_rate": cli_args.learning_rate,
        "mlm_probability": cli_args.mlm_probability,
        "structure_mask_policy": "zero",
        "mask_replacement_token": "[FG_MASK]",
        "no_cache": cli_args.no_cache,
    }

    model = SmilesLanguageModelingModelWithAtomIndex(
        model_type="bert",
        model_name=None,
        max_atom_idx=cli_args.max_atom_idx,
        max_distance=cli_args.max_distance,
        args=model_args,
        use_cuda=use_cuda,
    )
    model.train_model(train_file=cli_args.train_file, eval_file=cli_args.eval_file)


if __name__ == "__main__":
    main()
