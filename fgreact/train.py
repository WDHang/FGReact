"""Train the FGReact masked language model or EC3 classifier."""

import argparse
import copy
import json
import math
from pathlib import Path
import shutil
import tempfile

import torch
from torch.utils.data import DataLoader
from transformers import BertConfig, get_linear_schedule_with_warmup

from ._core.atom_index_bert import (
    BertForMaskedLMWithAtomIndex,
    BertForSequenceClassificationWithAtomIndexAndTokenExchange,
)
from ._training_data import (
    ReactionBatch, mask_reaction, read_labeled_reactions, read_reactions, token_ids,
)
from .inference import _bundle_tokenizer, load_pretrained_model, sha256


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", default="cpu", help="PyTorch device, such as cpu or cuda")
    common.add_argument("--fp16", action="store_true", help="Use mixed precision on CUDA")
    common.add_argument("--epochs", type=int, default=100)
    common.add_argument("--eval-batch-size", type=int, default=8)
    common.add_argument("--workers", type=int, default=0, help="Data loader workers")
    common.add_argument("--seed", type=int, default=42)
    common.add_argument("--warmup-ratio", type=float, default=0.06)
    common.add_argument("--warmup-steps", type=int, help="Override the warmup ratio")
    common.add_argument("--checkpoint-steps", type=int, help="Validate and save every N steps, plus each epoch")
    common.add_argument("--log-steps", type=int, default=100)
    common.add_argument("--limit-train", type=int, help="Use at most this many training reactions")
    common.add_argument("--limit-validation", type=int, help="Use at most this many validation reactions")
    common.add_argument("--batch-size", type=int)
    common.add_argument("--max-length", type=int, help="Maximum number of tokens, including CLS and SEP")
    common.add_argument("--learning-rate", type=float)
    common.add_argument("--structure-learning-rate", type=float)
    common.add_argument("--weight-decay", type=float)
    common.add_argument("--output", type=Path, help="New directory for training results")

    commands = parser.add_subparsers(dest="stage", required=True)
    pretrain = commands.add_parser("pretrain", parents=[common], help="Pretrain on chemical reactions")
    pretrain.add_argument("--train-data", type=Path, default=Path("data/uspto_train.txt.gz"))
    pretrain.add_argument("--validation-data", type=Path, default=Path("data/uspto_validation.txt.gz"))
    pretrain.add_argument("--config", type=Path, default=Path("fgreact/models/pretrained/config.json"))
    pretrain.add_argument("--vocab", type=Path, default=Path("fgreact/models/pretrained/vocab.txt"))
    pretrain.add_argument("--mlm-probability", type=float, default=0.15)
    finetune = commands.add_parser("finetune", parents=[common], help="Fine-tune an EC3 classifier")
    finetune.add_argument("--data", type=Path, default=Path("data/fgreact_enzymemap.csv"))
    finetune.add_argument("--pretrained-model", type=Path, default=Path("fgreact/models/pretrained"))
    finetune.add_argument("--classifier-learning-rate", type=float, default=2e-5)
    args = parser.parse_args()
    if args.stage == "pretrain":
        defaults = dict(
            batch_size=64, max_length=256, learning_rate=1e-4, structure_learning_rate=2e-4,
            weight_decay=0.0, checkpoint_steps=2000, output=Path("outputs/pretraining"),
        )
    else:
        defaults = dict(
            batch_size=16, max_length=512, learning_rate=1e-5, structure_learning_rate=2e-5,
            weight_decay=0.01, checkpoint_steps=0, output=Path("outputs/fine_tuning"),
        )
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)

    for name in ("epochs", "batch_size", "eval_batch_size", "limit_train", "limit_validation",
                 "learning_rate", "structure_learning_rate", "classifier_learning_rate"):
        value = getattr(args, name, None)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    for name in ("workers", "checkpoint_steps", "log_steps", "warmup_steps", "weight_decay"):
        value = getattr(args, name)
        if value is not None and value < 0:
            parser.error(f"--{name.replace('_', '-')} must be nonnegative")
    if not 0 <= args.warmup_ratio < 1:
        parser.error("--warmup-ratio must be in [0, 1)")
    if args.stage == "pretrain" and not 0 < args.mlm_probability <= 1:
        parser.error("--mlm-probability must be in (0, 1]")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    return args


def prepare(args):
    if args.stage == "pretrain":
        config = BertConfig.from_json_file(str(args.config))
        tokenizer = _bundle_tokenizer(args.vocab, config)
        model = BertForMaskedLMWithAtomIndex(config)
        train = read_reactions(args.train_data, args.limit_train)
        validation = read_reactions(args.validation_data, args.limit_validation)
        return model, tokenizer, args.vocab, train, validation, None

    train, validation, labels = read_labeled_reactions(args.data, args.limit_train, args.limit_validation)
    pretrained, tokenizer = load_pretrained_model(args.pretrained_model)
    config = copy.deepcopy(pretrained.config)
    config.id2label = labels
    config.label2id = {label: index for index, label in labels.items()}
    model = BertForSequenceClassificationWithAtomIndexAndTokenExchange(config)
    missing, unexpected = model.bert.load_state_dict(pretrained.bert.state_dict(), strict=False)
    if set(missing) != {"pooler.dense.weight", "pooler.dense.bias"} or unexpected:
        raise ValueError("The pretrained encoder does not match the FGReact classifier")
    model.CLS_TOKEN_ID, model.SEP_TOKEN_ID, model.DOT_TOKEN_ID, model.ARROW_TOKEN_ID = token_ids(tokenizer)
    return model, tokenizer, args.pretrained_model / "vocab.txt", train, validation, labels


def make_optimizer(model, args):
    structure_embeddings = (
        "bert.embeddings.shared_atom_embedding", "bert.embeddings.distance_embedding",
        "bert.embeddings.chirality_type_embedding", "bert.embeddings.bond_type_embedding",
        "bert.embeddings.bond_stereo_embedding",
    )
    groups = {}
    for name, parameter in model.named_parameters():
        rate = args.learning_rate
        if name.startswith(structure_embeddings):
            rate = args.structure_learning_rate
        elif args.stage == "finetune" and name.startswith(("classifier.", "bert.pooler.")):
            rate = args.classifier_learning_rate
        decay = 0.0 if name.endswith(("bias", "LayerNorm.weight")) else args.weight_decay
        groups.setdefault((rate, decay), []).append(parameter)
    return torch.optim.AdamW([
        {"params": parameters, "lr": rate, "weight_decay": decay}
        for (rate, decay), parameters in groups.items()
    ])


def save_checkpoint(model, vocab, labels, max_length, destination):
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir()
        torch.save(model.state_dict(), bundle / "pytorch_model.bin")
        shutil.copyfile(vocab, bundle / "vocab.txt")
        assets = ["pytorch_model.bin", "vocab.txt"]
        if labels is not None:
            (bundle / "label_map.json").write_text(json.dumps(labels, indent=2) + "\n")
            assets.append("label_map.json")
        config = model.config.to_dict()
        config.pop("_name_or_path", None)
        config["architectures"] = [type(model).__name__]
        config["fgreact"] = {
            "max_length": max_length,
            "sha256": {name: sha256(bundle / name) for name in assets},
        }
        (bundle / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        bundle.rename(destination)


def model_batch(batch, device, tokenizer, ids, args, generator):
    batch = {name: value.to(device, non_blocking=True) for name, value in batch.items()}
    if args.stage == "pretrain":
        mask_reaction(batch, tokenizer, ids, args.mlm_probability, generator)
    return batch


@torch.no_grad()
def evaluate(model, loader, device, tokenizer, ids, args):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(args.seed)
    loss_sum = count = correct = skipped = 0
    for batch, dropped in loader:
        skipped += dropped
        if batch is None:
            continue
        batch = model_batch(batch, device, tokenizer, ids, args, generator)
        labels = batch["labels"]
        outputs = model(**batch, return_dict=True)
        size = int((labels != -100).sum())
        loss_sum += outputs.loss.item() * size
        count += size
        if args.stage == "finetune":
            correct += int((outputs.logits.argmax(dim=-1) == labels).sum())
    if not count:
        raise ValueError("No validation reactions fit the token limit")
    result = {"validation_loss": loss_sum / count, "validation_skipped": skipped}
    if args.stage == "finetune":
        result["validation_accuracy"] = correct / count
    return result


def train(args):
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Choose a CPU or CUDA device")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if args.fp16 and device.type != "cuda":
        raise ValueError("--fp16 requires CUDA")
    torch.manual_seed(args.seed)
    model, tokenizer, vocab, train_data, validation_data, labels = prepare(args)
    if not train_data or not validation_data:
        raise ValueError("Training and validation data must both contain reactions")
    if not 5 <= args.max_length <= model.config.max_position_embeddings:
        raise ValueError("The token limit must fit the model's position embeddings")

    args.output.mkdir(parents=True, exist_ok=False)
    model.to(device)
    ids = token_ids(tokenizer)
    collate = ReactionBatch(tokenizer, args.max_length, labels is not None)
    options = {
        "collate_fn": collate, "num_workers": args.workers,
        "pin_memory": device.type == "cuda", "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed), **options,
    )
    validation_loader = DataLoader(validation_data, batch_size=args.eval_batch_size, **options)
    optimizer = make_optimizer(model, args)
    total_steps = len(train_loader) * args.epochs
    warmup = args.warmup_steps if args.warmup_steps is not None else math.ceil(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, min(warmup, total_steps - 1), total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=args.fp16)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    step = last_saved = 0
    best_score, best = float("inf"), None

    def record(epoch, loss, skipped):
        nonlocal last_saved, best_score, best
        metrics = evaluate(model, validation_loader, device, tokenizer, ids, args)
        summary = {"epoch": epoch, "step": step, "train_loss": loss, "train_skipped": skipped, **metrics}
        if not math.isfinite(summary["validation_loss"]):
            raise FloatingPointError("Validation loss is not finite")
        checkpoint = args.output / f"step-{step:08d}"
        save_checkpoint(model, vocab, labels, args.max_length, checkpoint)
        score = metrics["validation_loss"] if labels is None else -metrics["validation_accuracy"]
        if score < best_score:
            best_score, best = score, checkpoint
        summary["checkpoint"] = checkpoint.name
        with (args.output / "metrics.jsonl").open("a") as file:
            file.write(json.dumps(summary) + "\n")
        print(json.dumps(summary), flush=True)
        last_saved = step
        model.train()

    model.train()
    for epoch in range(1, args.epochs + 1):
        loss_sum = updates = skipped = 0
        for batch, dropped in train_loader:
            skipped += dropped
            if batch is None:
                continue
            batch = model_batch(batch, device, tokenizer, ids, args, generator)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.fp16):
                loss = model(**batch, return_dict=True).loss
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError("Training loss is not finite")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not args.fp16)
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < scale:
                continue
            scheduler.step()
            step, updates = step + 1, updates + 1
            loss_sum += value
            if args.log_steps and step % args.log_steps == 0:
                print(f"Epoch {epoch}, step {step}: training loss {loss_sum / updates:.6f}", flush=True)
            if args.checkpoint_steps and step % args.checkpoint_steps == 0:
                record(epoch, loss_sum / updates, skipped)
        if not updates:
            raise ValueError("No optimizer updates completed this epoch. Check the token limit and precision.")
        if step != last_saved:
            record(epoch, loss_sum / updates, skipped)

    with tempfile.TemporaryDirectory(dir=args.output) as temporary:
        bundle = Path(temporary) / "best"
        shutil.copytree(best, bundle)
        bundle.rename(args.output / "best_model")
    print(f"Best model saved to {args.output / 'best_model'}", flush=True)


if __name__ == "__main__":
    train(parse_args())
