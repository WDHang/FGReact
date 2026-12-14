"""Read reaction datasets and prepare FGReact training batches."""

import csv
import gzip
from itertools import islice

import torch

from ._core.fg import get_atom_env_for_rxn
from .fragmentation import validate_reaction


def read_reactions(path, limit):
    lfs_header = b"version https://git-lfs.github.com/spec/v1\n"
    with path.open("rb") as file:
        if file.read(len(lfs_header)) == lfs_header:
            raise ValueError(f"{path} is a Git LFS pointer. Run git lfs pull from the repository root.")
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", encoding="utf-8") as file:
        return list(islice(((text.strip(), None) for text in file if text.strip()), limit))


def read_labeled_reactions(path, limit_train, limit_validation):
    required = {"reaction_smiles", "ec3", "label_id", "split"}
    train, validation = [], []
    labels = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} needs the columns {', '.join(sorted(required))}")
        for row in reader:
            label, ec3 = int(row["label_id"]), row["ec3"].strip()
            if not ec3:
                raise ValueError(f"Empty EC3 class for label {label} in {path}")
            if labels.setdefault(label, ec3) != ec3:
                raise ValueError(f"Label {label} maps to multiple EC3 classes in {path}")
            split = row["split"].strip().lower()
            example = (row["reaction_smiles"].strip(), label)
            if split == "train":
                if limit_train is None or len(train) < limit_train:
                    train.append(example)
            elif split in {"val", "validation"}:
                if limit_validation is None or len(validation) < limit_validation:
                    validation.append(example)
            elif split != "test":
                raise ValueError(f"Unknown split {split!r} in {path}")
    if len(labels) < 2 or set(labels) != set(range(len(labels))) or len(set(labels.values())) != len(labels):
        raise ValueError("EC3 labels must be unique and label_id values must be consecutive from 0")
    return train, validation, labels


class ReactionBatch:
    def __init__(self, tokenizer, max_length, labeled):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.labeled = labeled

    def __call__(self, examples):
        texts, lengths, labels = [], [], []
        for reaction, label in examples:
            validate_reaction(reaction)
            tokens = get_atom_env_for_rxn(reaction)
            length = len(tokens) + 2  # CLS and SEP
            if length > self.max_length:
                continue
            texts.append(" ".join(tokens))
            lengths.append(length)
            labels.append(label)
        skipped = len(examples) - len(texts)
        if not texts:
            return None, skipped
        batch = self.tokenizer.batch_encode_with_atom_indices_and_distances(
            texts, max_length=max(lengths), padding="max_length", truncation=False,
        )
        if batch["attention_mask"].sum(dim=1).tolist() != lengths:
            raise RuntimeError("Training tokens and structural annotations are misaligned")
        if self.labeled:
            batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return batch, skipped


def token_ids(tokenizer):
    dot_id = tokenizer.convert_tokens_to_ids(".")
    arrow_id = tokenizer.convert_tokens_to_ids(">>")
    ids = (tokenizer.cls_token_id, tokenizer.sep_token_id, dot_id, arrow_id)
    if tokenizer.unk_token_id in ids or len(set(ids)) != len(ids):
        raise ValueError("The vocabulary needs distinct CLS, SEP, molecule, and reaction tokens")
    return ids


def mask_reaction(batch, tokenizer, special_ids, probability, generator):
    """Mask AEFG tokens and remove their aligned structural features."""
    input_ids = batch["input_ids"]
    eligible = batch["attention_mask"] != 0
    for token_id in special_ids:
        eligible &= input_ids != token_id
    draws = torch.rand(input_ids.shape, device=input_ids.device, generator=generator)
    masked = eligible & (draws < probability)
    if not masked.any():
        if not eligible.any():
            raise ValueError("An MLM batch must contain at least one maskable token")
        position = draws.masked_fill(~eligible, 2).argmin()
        masked.view(-1)[position] = True

    labels = input_ids.masked_fill(~masked, -100)
    replacements = torch.rand(input_ids.shape, device=input_ids.device, generator=generator)
    replace_mask = masked & (replacements < 0.8)
    replace_random = masked & (replacements >= 0.8) & (replacements < 0.9)

    mask_id = tokenizer.convert_tokens_to_ids("[FG_MASK]")
    if mask_id == tokenizer.unk_token_id:
        mask_id = tokenizer.mask_token_id
    input_ids[replace_mask] = mask_id
    random_ids = torch.randint(len(tokenizer), input_ids.shape, device=input_ids.device, generator=generator)
    input_ids[replace_random] = random_ids[replace_random]
    for name, features in batch.items():
        if name not in {"input_ids", "attention_mask", "token_type_ids"}:
            features[masked] = 0
    batch["labels"] = labels
    return batch
