"""Local, strict-loading inference without SimpleTransformers or network calls."""

import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import torch
from transformers import BertConfig

from ._core.atom_index_bert import (
    BertForMaskedLMWithAtomIndex,
    BertForSequenceClassificationWithAtomIndexAndTokenExchange,
)
from ._core.tokenization import SmilesTokenizerWithAtomIndex
from .fragmentation import fragment_reaction, validate_reaction


def sha256(path):
    digest = hashlib.sha256()
    with open(str(path), "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _bundle_config(model_dir, required_assets):
    config = BertConfig.from_json_file(str(model_dir / "config.json"))
    settings = getattr(config, "fgreact", None)
    if not isinstance(settings, dict):
        raise ValueError("Missing FGReact settings in config.json")
    checksums = settings.get("sha256", {})
    if not isinstance(checksums, dict) or set(checksums) != required_assets:
        raise ValueError("Missing model asset checksums in config.json")
    lfs_header = b"version https://git-lfs.github.com/spec/v1\n"
    with (model_dir / "pytorch_model.bin").open("rb") as weights:
        if weights.read(len(lfs_header)) == lfs_header:
            raise ValueError("Model weights need to be downloaded. Run git lfs pull from the repository root.")
    for filename, expected in checksums.items():
        if sha256(model_dir / filename) != expected:
            raise ValueError("Model bundle checksum mismatch: " + filename)
    return config


def _bundle_tokenizer(vocab_path, config):
    tokenizer = SmilesTokenizerWithAtomIndex(str(vocab_path), do_lower_case=False)
    if len(tokenizer) != config.vocab_size:
        raise ValueError("Vocabulary size differs from checkpoint configuration")
    return tokenizer


def _load_weights(model, model_dir):
    weights = str(model_dir / "pytorch_model.bin")
    try:
        state = torch.load(weights, map_location="cpu", weights_only=True)
    except TypeError:
        warnings.warn("This Torch version lacks weights_only loading; use trusted model bundles only")
        state = torch.load(weights, map_location="cpu")
    model.load_state_dict(state, strict=True)


def load_pretrained_model(model_dir, *, device="cpu"):
    """Return the pretrained FGReact masked language model and tokenizer."""
    model_dir = Path(model_dir)
    config = _bundle_config(model_dir, {"pytorch_model.bin", "vocab.txt"})
    tokenizer = _bundle_tokenizer(model_dir / "vocab.txt", config)
    model = BertForMaskedLMWithAtomIndex(config)
    _load_weights(model, model_dir)
    return model.to(torch.device(device)).eval(), tokenizer


class FGReact:
    """Load a trusted, exported FGReact EC3 bundle on CPU or CUDA."""

    def __init__(self, model_dir, device="cpu"):
        self.model_dir = Path(model_dir)
        self.config = _bundle_config(self.model_dir, {"label_map.json", "pytorch_model.bin", "vocab.txt"})
        self.max_length = self.config.fgreact.get("max_length")
        if not isinstance(self.max_length, int) or not 2 <= self.max_length <= self.config.max_position_embeddings:
            raise ValueError("Invalid FGReact max_length in config.json")
        self.labels = json.loads((self.model_dir / "label_map.json").read_text())
        if set(self.labels) != {str(index) for index in range(self.config.num_labels)}:
            raise ValueError("EC3 label map does not cover the classifier outputs")
        self.tokenizer = _bundle_tokenizer(self.model_dir / "vocab.txt", self.config)
        self.device = torch.device(device)
        self.model = BertForSequenceClassificationWithAtomIndexAndTokenExchange(self.config)
        _load_weights(self.model, self.model_dir)
        self.model.DOT_TOKEN_ID = self.tokenizer.convert_tokens_to_ids(".")
        self.model.ARROW_TOKEN_ID = self.tokenizer.convert_tokens_to_ids(">>")
        self.model.CLS_TOKEN_ID = self.tokenizer.cls_token_id
        self.model.SEP_TOKEN_ID = self.tokenizer.sep_token_id
        self.model.to(self.device).eval()

    def _batch(self, reactions):
        for reaction in reactions:
            validate_reaction(reaction)
        lengths = [len(self.tokenizer.tokenizer.tokenize_with_atom_indices_and_distances(reaction)[0]) + 2
                   for reaction in reactions]
        if any(length > self.max_length for length in lengths):
            warnings.warn("Input exceeds {} FG tokens and will be truncated".format(self.max_length))
        encoded = self.tokenizer.batch_encode_with_atom_indices_and_distances(
            reactions, max_length=self.max_length, padding="max_length", truncation=True, return_tensors="pt")
        return {key: value.to(self.device) for key, value in encoded.items()}

    def _views(self, encoded, cts_average):
        yield encoded
        if cts_average:
            yield self.model.augment_all_inputs(**encoded)

    @torch.no_grad()
    def predict(self, reactions, *, batch_size=16, cts_average=False):
        """Return one EC3 label per reaction, in input order.

        Predictions use the original view by default.
        """
        self._check_inputs(reactions, batch_size)
        results = []
        for start in range(0, len(reactions), batch_size):
            encoded = self._batch(reactions[start:start + batch_size])
            logits = []
            for view in self._views(encoded, cts_average):
                output = self.model.bert(**view, return_dict=True)
                features = output.pooler_output if self.model.use_pooler_for_classification else output.last_hidden_state[:, 0]
                logits.append(self.model.classifier(features))
            indices = torch.stack(logits).mean(0).argmax(dim=-1)
            results.extend(self.labels[str(index)] for index in indices.cpu().tolist())
        return results

    @torch.no_grad()
    def attention(self, reaction):
        """Return mean CLS attention for each functional-group token in input order."""
        fragments = fragment_reaction(reaction)
        tokens = fragments["tokens"]
        sequence_length = len(tokens) + 2
        if sequence_length > self.max_length:
            raise ValueError("Reaction exceeds the model's token limit for attention visualization")

        encoded = self._batch([reaction])
        if encoded["attention_mask"][0].sum().item() != sequence_length:
            raise RuntimeError("Model tokens do not match the functional-group sequence")
        output = self.model.bert(**encoded, output_attentions=True, return_dict=True)
        cls_rows = torch.stack([layer[0, :, 0, :] for layer in output.attentions])
        mean_attention = cls_rows.mean(dim=(0, 1)).cpu().tolist()
        positions = (index for index, token in enumerate(tokens, 1) if token not in (".", ">>"))
        return [
            dict(unit, attention=mean_attention[index])
            for unit, index in zip(fragments["units"], positions)
        ]

    def plot_attention(self, reaction, output):
        """Save a molecule-grouped attention chart and return its path."""
        from ._attention_plot import save_attention

        return save_attention(self.attention(reaction), output)

    @staticmethod
    def _check_inputs(reactions, batch_size):
        if isinstance(reactions, str) or not isinstance(reactions, (list, tuple)):
            raise TypeError("Pass a list of Reaction SMILES, not one string")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

    @torch.no_grad()
    def encode(self, reactions, batch_size=16, pooling="pooler", cts_average=True, normalize=False):
        """Extract 512-dimensional vectors in input order.

        pooler + CTS average reproduces the existing FGReact retrieval extractor.
        cls means raw final-layer CLS; mean includes non-padding special tokens.
        """
        self._check_inputs(reactions, batch_size)
        if pooling not in ("pooler", "cls", "mean"):
            raise ValueError("pooling must be pooler, cls or mean")
        vectors = []
        for start in range(0, len(reactions), batch_size):
            encoded = self._batch(reactions[start:start + batch_size])
            pooled = []
            for view in self._views(encoded, cts_average):
                output = self.model.bert(**view, return_dict=True)
                if pooling == "pooler":
                    vector = output.pooler_output
                elif pooling == "cls":
                    vector = output.last_hidden_state[:, 0]
                else:
                    mask = view["attention_mask"].unsqueeze(-1).float()
                    vector = (output.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1)
                pooled.append(vector)
            vector = torch.stack(pooled).mean(0)
            if normalize:
                vector = torch.nn.functional.normalize(vector, dim=-1)
            vectors.append(vector.cpu().numpy())
        return np.concatenate(vectors) if vectors else np.empty((0, self.config.hidden_size), dtype=np.float32)
