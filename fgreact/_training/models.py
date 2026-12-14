# Modified for atom-aware FGReact training.

__all__ = ['logger', 'SmilesLanguageModelingModel', 'SmilesClassificationModel',
           'SmilesLanguageModelingModelWithAtomIndex', 'SmilesClassificationModelWithAtomIndex',
           'SmilesClassificationModelWithAtomIndexAndTokenExchange',
           'SmilesClassificationModelWithAtomIndexAndSupCon',
           'AtomIndexMLMDataset', 'AtomIndexClassificationDataset']


# Cell
# optional

import os
import numpy as np
import pandas as pd
import torch
import logging
import random
import warnings
import hashlib

import sklearn
import math

from torch.utils.data import Dataset, DataLoader, RandomSampler, SequentialSampler
from tqdm.auto import tqdm, trange
from transformers import get_linear_schedule_with_warmup
from torch.optim import AdamW

from transformers import (
    BertConfig, BertForMaskedLM, AlbertConfig, AlbertForMaskedLM
)

# Import custom atom index models
from .._core.atom_index_bert import (
    BertForMaskedLMWithAtomIndex,
    BertForSequenceClassificationWithAtomIndex,
    BertForSequenceClassificationWithAtomIndexAndTokenExchange,
    BertForSequenceClassificationWithAtomIndexAndSupCon
)

try:
    import wandb
    wandb_available = True
except ImportError:
    wandb_available = False

from .._core.tokenization import SmilesTokenizer, SmilesTokenizerWithAtomIndex


# from .tokenization import SmilesTokenizer
logger = logging.getLogger(__name__)

try:
    import simpletransformers
    # The original results were obtained with simpletransformers==0.34.4 and transformers==2.11.0")
except ImportError:
    raise ImportError('To use this extension, please install simpletransformers ( "pip install simpletransformers==0.61.13"')


# Cell
# optional
from simpletransformers.config.global_args import global_args
from simpletransformers.language_modeling import (
    LanguageModelingModel

)

class SmilesLanguageModelingModel(LanguageModelingModel):
    def __init__(
        self,
        model_type,
        model_name,
        generator_name=None,
        discriminator_name=None,
        train_files=None,
        args=None,
        use_cuda=True,
        cuda_device=-1,
        **kwargs,
    ):

        """
        Initializes a LanguageModelingModel.
        Main difference to https://github.com/ThilinaRajapakse/simpletransformers/blob/master/simpletransformers/classification/classification_model.py
        is that it uses a SmilesTokenizer instead of the original Tokenizer.
        Args:
            model_type: The type of model bert (other model types could be implemented)
            model_name: Default Transformer model name or path to a directory containing Transformer model file (pytorch_nodel.bin).
            generator_name (optional): A pretrained model name or path to a directory containing an ELECTRA generator model.
            discriminator_name (optional): A pretrained model name or path to a directory containing an ELECTRA discriminator model.
            args (optional): Default args will be used if this parameter is not provided. If provided, it should be a dict containing the args that should be changed in the default args.
            train_files (optional): List of files to be used when training the tokenizer.
            use_cuda (optional): Use GPU if available. Setting to False will force model to use CPU only.
            cuda_device (optional): Specific GPU that should be used. Will use the first available GPU by default.
            **kwargs (optional): For providing proxies, force_download, resume_download, cache_dir and other options specific to the 'from_pretrained' implementation where this will be supplied.
        """  # noqa: ignore flake8"

        MODEL_CLASSES = {
            "bert": (BertConfig, BertForMaskedLM, SmilesTokenizer),
            "albert": (AlbertConfig, AlbertForMaskedLM, SmilesTokenizer)


        }

        self.args = self._load_model_args(model_name)

        if isinstance(args, dict):
            self.args.update_from_dict(args)
        elif isinstance(args, LanguageModelingArgs):
            self.args = args

        if "sweep_config" in kwargs:
            self.is_sweeping = True
            sweep_config = kwargs.pop("sweep_config")
            sweep_values = sweep_config_to_sweep_values(sweep_config)
            self.args.update_from_dict(sweep_values)
        else:
            self.is_sweeping = False

        if self.args.manual_seed:
            random.seed(self.args.manual_seed)
            np.random.seed(self.args.manual_seed)
            torch.manual_seed(self.args.manual_seed)
            if self.args.n_gpu > 0:
                torch.cuda.manual_seed_all(self.args.manual_seed)

        if self.args.local_rank != -1:
            logger.info(f"local_rank: {self.args.local_rank}")
            torch.distributed.init_process_group(backend="nccl")
            cuda_device = self.args.local_rank

        if use_cuda:
            if torch.cuda.is_available():
                if cuda_device == -1:
                    self.device = torch.device("cuda")
                else:
                    self.device = torch.device(f"cuda:{cuda_device}")
            else:
                raise ValueError(
                    "'use_cuda' set to True when cuda is unavailable."
                    " Make sure CUDA is available or set use_cuda=False."
                )
        else:
            self.device = "cpu"

        self.results = {}

        if not use_cuda:
            self.args.fp16 = False  # args.fp16 = False

        self.args.model_name = model_name
        self.args.model_type = model_type

        config_class, model_class, tokenizer_class = MODEL_CLASSES[model_type] # (BertConfig, BertForMaskedLM, SmilesTokenizer)
        self.tokenizer_class = tokenizer_class
        new_tokenizer = False

        if self.args.vocab_path:
            self.tokenizer = tokenizer_class(self.args.vocab_path, do_lower_case=False)
        elif self.args.tokenizer_name:
            self.tokenizer = tokenizer_class.from_pretrained(self.args.tokenizer_name, cache_dir=self.args.cache_dir)
        elif self.args.model_name:
            if self.args.model_name == "electra":
                self.tokenizer = tokenizer_class.from_pretrained(
                    generator_name, cache_dir=self.args.cache_dir, **kwargs
                )
                self.args.tokenizer_name = self.args.model_name
            else:
                self.tokenizer = tokenizer_class.from_pretrained(model_name, cache_dir=self.args.cache_dir, **kwargs)
                self.args.tokenizer_name = self.args.model_name
        else:
            if not train_files:
                raise ValueError(
                    "model_name and tokenizer_name are not specified."
                    "You must specify train_files to train a Tokenizer."
                )
            else:
                self.train_tokenizer(train_files)
                new_tokenizer = True

        if self.args.config_name:
            self.config = config_class.from_pretrained(self.args.config_name, cache_dir=self.args.cache_dir)
        elif self.args.model_name and self.args.model_name != "electra":
            self.config = config_class.from_pretrained(model_name, cache_dir=self.args.cache_dir, **kwargs)
        else:
            self.config = config_class(**self.args.config, **kwargs)
        if self.args.vocab_size:
            self.config.vocab_size = self.args.vocab_size
        if new_tokenizer:
            self.config.vocab_size = len(self.tokenizer)

        if self.args.model_type == "electra":
            if generator_name:
                self.generator_config = ElectraConfig.from_pretrained(generator_name)
            elif self.args.model_name:
                self.generator_config = ElectraConfig.from_pretrained(
                    os.path.join(self.args.model_name, "generator_config"), **kwargs,
                )
            else:
                self.generator_config = ElectraConfig(**self.args.generator_config, **kwargs)
                if new_tokenizer:
                    self.generator_config.vocab_size = len(self.tokenizer)

            if discriminator_name:
                self.discriminator_config = ElectraConfig.from_pretrained(discriminator_name)
            elif self.args.model_name:
                self.discriminator_config = ElectraConfig.from_pretrained(
                    os.path.join(self.args.model_name, "discriminator_config"), **kwargs,
                )
            else:
                self.discriminator_config = ElectraConfig(**self.args.discriminator_config, **kwargs)
                if new_tokenizer:
                    self.discriminator_config.vocab_size = len(self.tokenizer)

        if self.args.block_size <= 0:
            self.args.block_size = min(self.args.max_seq_length, self.tokenizer.model_max_length)
        else:
            self.args.block_size = min(self.args.block_size, self.tokenizer.model_max_length, self.args.max_seq_length)

        if self.args.model_name:
            if self.args.model_type == "electra":
                if self.args.model_name == "electra":
                    generator_model = ElectraForMaskedLM.from_pretrained(generator_name)
                    discriminator_model = ElectraForPreTraining.from_pretrained(discriminator_name)

                    self.model = ElectraForLanguageModelingModel(
                        config=self.config,
                        generator_model=generator_model,
                        discriminator_model=discriminator_model,
                        generator_config=self.generator_config,
                        discriminator_config=self.discriminator_config,
                        tie_generator_and_discriminator_embeddings=self.args.tie_generator_and_discriminator_embeddings,
                    )


                    model_to_resize = (
                        self.model.generator_model.module
                        if hasattr(self.model.generator_model, "module")
                        else self.model.generator_model
                    )
                    model_to_resize.resize_token_embeddings(len(self.tokenizer))

                    model_to_resize = (
                        self.model.discriminator_model.module
                        if hasattr(self.model.discriminator_model, "module")
                        else self.model.discriminator_model
                    )
                    model_to_resize.resize_token_embeddings(len(self.tokenizer))
                    self.model.generator_model = generator_model
                    self.model.discriminator_model = discriminator_model
                else:

                    self.model = model_class.from_pretrained(
                        model_name,
                        config=self.config,
                        cache_dir=self.args.cache_dir,
                        generator_config=self.generator_config,
                        discriminator_config=self.discriminator_config,
                        **kwargs,
                    )
                    self.model.load_state_dict(
                        torch.load(os.path.join(self.args.model_name, "pytorch_model.bin"), map_location=self.device)
                    )
            else:

                self.model = model_class.from_pretrained(
                    model_name, config=self.config, cache_dir=self.args.cache_dir, **kwargs,
                )
        else:

            logger.info(" Training language model from scratch")
            if self.args.model_type == "electra":

                generator_model = ElectraForMaskedLM(config=self.generator_config)
                discriminator_model = ElectraForPreTraining(config=self.discriminator_config)


                self.model = ElectraForLanguageModelingModel(
                    config=self.config,
                    generator_model=generator_model,
                    discriminator_model=discriminator_model,
                    generator_config=self.generator_config,
                    discriminator_config=self.discriminator_config,
                    tie_generator_and_discriminator_embeddings=self.args.tie_generator_and_discriminator_embeddings,
                )

                model_to_resize = (
                    self.model.generator_model.module
                    if hasattr(self.model.generator_model, "module")
                    else self.model.generator_model
                )
                model_to_resize.resize_token_embeddings(len(self.tokenizer))

                model_to_resize = (
                    self.model.discriminator_model.module
                    if hasattr(self.model.discriminator_model, "module")
                    else self.model.discriminator_model
                )
                model_to_resize.resize_token_embeddings(len(self.tokenizer))
            else:

                self.model = model_class(config=self.config)
                model_to_resize = self.model.module if hasattr(self.model, "module") else self.model
                model_to_resize.resize_token_embeddings(len(self.tokenizer))

        if model_type in ["camembert", "xlmroberta"]:

            warnings.warn(
                f"use_multiprocessing automatically disabled as {model_type}"
                " fails when using multiprocessing for feature conversion."
            )
            self.args.use_multiprocessing = False

        if self.args.wandb_project and not wandb_available:

            warnings.warn("wandb_project specified but wandb is not available. Wandb disabled.")
            self.args.wandb_project = None


# Cell

from simpletransformers.config.model_args import ClassificationArgs
from simpletransformers.classification import ClassificationModel

from simpletransformers.classification.classification_model import (MODELS_WITHOUT_SLIDING_WINDOW_SUPPORT,
                                               MODELS_WITHOUT_CLASS_WEIGHTS_SUPPORT,
                                               MODELS_WITH_EXTRA_SEP_TOKEN,
                                               MODELS_WITH_ADD_PREFIX_SPACE)
from transformers import BertForSequenceClassification


class SmilesClassificationModel(ClassificationModel):
    def __init__(
        self,
        model_type,
        model_name,
        tokenizer_type=None,
        tokenizer_name=None,
        num_labels=None,
        weight=None,
        args=None,
        use_cuda=True,
        cuda_device=-1,
        onnx_execution_provider=None,
        freeze_encoder=False,
        freeze_all_but_one=False,
        **kwargs,
    ):

        """
        Initializes a SmilesClassificationModel model.

        Main difference to https://github.com/ThilinaRajapakse/simpletransformers/blob/master/simpletransformers/classification/classification_model.py
        is that it uses a SmilesTokenizer instead of the original Tokenizer

        Args:
            model_type: The type of model (bert, xlnet, xlm, roberta, distilbert)
            model_name: The exact architecture and trained weights to use. This may be a Hugging Face Transformers compatible pre-trained model, a community model, or the path to a directory containing model files.
            tokenizer_type: The type of tokenizer (auto, bert, xlnet, xlm, roberta, distilbert, etc.) to use. If a string is passed, Simple Transformers will try to initialize a tokenizer class from the available MODEL_CLASSES.
                                Alternatively, a Tokenizer class (subclassed from PreTrainedTokenizer) can be passed.
            tokenizer_name: The name/path to the tokenizer. If the tokenizer_type is not specified, the model_type will be used to determine the type of the tokenizer.
            num_labels (optional): The number of labels or classes in the dataset.
            weight (optional): A list of length num_labels containing the weights to assign to each label for loss calculation.
            args (optional): Default args will be used if this parameter is not provided. If provided, it should be a dict containing the args that should be changed in the default args.
            use_cuda (optional): Use GPU if available. Setting to False will force model to use CPU only.
            cuda_device (optional): Specific GPU that should be used. Will use the first available GPU by default.
            onnx_execution_provider (optional): ExecutionProvider to use with ONNX Runtime. Will use CUDA (if use_cuda) or CPU (if use_cuda is False) by default
            freeze_encoder (optional): Do not train encoder (default: False).
            freeze_all_but_one (optional): Only train last encoder layer (default: False).
            **kwargs (optional): For providing proxies, force_download, resume_download, cache_dir and other options specific to the 'from_pretrained' implementation where this will be supplied.
        """  # noqa: ignore flake8"

        MODEL_CLASSES = {
            "bert": (BertConfig, BertForSequenceClassification, SmilesTokenizer),
        }

        if model_type not in MODEL_CLASSES.keys():
            raise NotImplementedException(f"Currently the following model types are implemented: {MODEL_CLASSES.keys()}")

        self.args = self._load_model_args(model_name)

        if isinstance(args, dict):
            self.args.update_from_dict(args)
        elif isinstance(args, ClassificationArgs):
            self.args = args

        if (
            model_type in MODELS_WITHOUT_SLIDING_WINDOW_SUPPORT
            and self.args.sliding_window
        ):
            raise ValueError(
                "{} does not currently support sliding window".format(model_type)
            )

        if self.args.thread_count:
            torch.set_num_threads(self.args.thread_count)

        if "sweep_config" in kwargs:
            self.is_sweeping = True
            sweep_config = kwargs.pop("sweep_config")
            sweep_values = sweep_config_to_sweep_values(sweep_config)
            self.args.update_from_dict(sweep_values)
        else:
            self.is_sweeping = False

        if self.args.manual_seed:
            random.seed(self.args.manual_seed)
            np.random.seed(self.args.manual_seed)
            torch.manual_seed(self.args.manual_seed)
            if self.args.n_gpu > 0:
                torch.cuda.manual_seed_all(self.args.manual_seed)

        if self.args.labels_list:
            if num_labels:
                assert num_labels == len(self.args.labels_list)
            if self.args.labels_map:
                try:
                    assert list(self.args.labels_map.keys()) == self.args.labels_list
                except AssertionError:
                    assert [
                        int(key) for key in list(self.args.labels_map.keys())
                    ] == self.args.labels_list
                    self.args.labels_map = {
                        int(key): value for key, value in self.args.labels_map.items()
                    }
            else:
                self.args.labels_map = {
                    label: i for i, label in enumerate(self.args.labels_list)
                }
        else:
            len_labels_list = 2 if not num_labels else num_labels
            self.args.labels_list = [i for i in range(len_labels_list)]

        config_class, model_class, tokenizer_class = MODEL_CLASSES[model_type]

        if tokenizer_type is not None:
            if isinstance(tokenizer_type, str):
                _, _, tokenizer_class = MODEL_CLASSES[tokenizer_type]
            else:
                tokenizer_class = tokenizer_type

        if num_labels:
            self.config = config_class.from_pretrained(
                model_name, num_labels=num_labels, **self.args.config
            )
            self.num_labels = num_labels
        else:
            self.config = config_class.from_pretrained(model_name, **self.args.config)
            self.num_labels = self.config.num_labels
        # V1 default: use CLS token features for classification head.
        if not hasattr(self.config, "use_pooler_for_classification"):
            self.config.use_pooler_for_classification = False

        if model_type in MODELS_WITHOUT_CLASS_WEIGHTS_SUPPORT and weight is not None:
            raise ValueError(
                "{} does not currently support class weights".format(model_type)
            )
        else:
            self.weight = weight

        if use_cuda:
            if torch.cuda.is_available():
                if cuda_device == -1:
                    self.device = torch.device("cuda")
                else:
                    self.device = torch.device(f"cuda:{cuda_device}")
            else:
                raise ValueError(
                    "'use_cuda' set to True when cuda is unavailable."
                    " Make sure CUDA is available or set use_cuda=False."
                )
        else:
            self.device = "cpu"

        if self.args.onnx:
            from onnxruntime import InferenceSession, SessionOptions

            if not onnx_execution_provider:
                onnx_execution_provider = (
                    "CUDAExecutionProvider" if use_cuda else "CPUExecutionProvider"
                )

            options = SessionOptions()

            if self.args.dynamic_quantize:
                model_path = quantize(Path(os.path.join(model_name, "onnx_model.onnx")))
                self.model = InferenceSession(
                    model_path.as_posix(), options, providers=[onnx_execution_provider]
                )
            else:
                model_path = os.path.join(model_name, "onnx_model.onnx")
                self.model = InferenceSession(
                    model_path, options, providers=[onnx_execution_provider]
                )
        else:
            if not self.args.quantized_model:
                if self.weight:
                    self.model = model_class.from_pretrained(
                        model_name,
                        config=self.config,
                        weight=torch.Tensor(self.weight).to(self.device),
                        **kwargs,
                    )
                else:
                    self.model = model_class.from_pretrained(
                        model_name, config=self.config, **kwargs
                    )
            else:
                quantized_weights = torch.load(
                    os.path.join(model_name, "pytorch_model.bin")
                )
                if self.weight:
                    self.model = model_class.from_pretrained(
                        None,
                        config=self.config,
                        state_dict=quantized_weights,
                        weight=torch.Tensor(self.weight).to(self.device),
                    )
                else:
                    self.model = model_class.from_pretrained(
                        None, config=self.config, state_dict=quantized_weights
                    )

            if self.args.dynamic_quantize:
                self.model = torch.quantization.quantize_dynamic(
                    self.model, {torch.nn.Linear}, dtype=torch.qint8
                )
            if self.args.quantized_model:
                self.model.load_state_dict(quantized_weights)
            if self.args.dynamic_quantize:
                self.args.quantized_model = True

        self.results = {}

        if not use_cuda:
            self.args.fp16 = False

        if self.args.fp16:
            try:
                from torch.cuda import amp
            except AttributeError:
                raise AttributeError(
                    "fp16 requires Pytorch >= 1.6. Please update Pytorch or turn off fp16."
                )

        if tokenizer_name is None:
            tokenizer_name = model_name

        if tokenizer_name in [
            "vinai/bertweet-base",
            "vinai/bertweet-covid19-base-cased",
            "vinai/bertweet-covid19-base-uncased",
        ]:
            self.tokenizer = tokenizer_class.from_pretrained(
                tokenizer_name,
                do_lower_case=self.args.do_lower_case,
                normalization=True,
                **kwargs,
            )
        else:
            self.tokenizer = tokenizer_class.from_pretrained(
                tokenizer_name, do_lower_case=self.args.do_lower_case, **kwargs
            )

        if self.args.special_tokens_list:
            self.tokenizer.add_tokens(
                self.args.special_tokens_list, special_tokens=True
            )
            self.model.resize_token_embeddings(len(self.tokenizer))

        self.args.model_name = model_name
        self.args.model_type = model_type
        self.args.tokenizer_name = tokenizer_name
        self.args.tokenizer_type = tokenizer_type

        if model_type in ["camembert", "xlmroberta"]:
            warnings.warn(
                f"use_multiprocessing automatically disabled as {model_type}"
                " fails when using multiprocessing for feature conversion."
            )
            self.args.use_multiprocessing = False

        if self.args.wandb_project and not wandb_available:
            warnings.warn(
                "wandb_project specified but wandb is not available. Wandb disabled."
            )
            self.args.wandb_project = None

        if freeze_encoder:
            for name, param in self.model.named_parameters():
                if 'classifier' in name:
                    continue
                param.requires_grad = False
        elif freeze_all_but_one:
            n_layers = self.model.config.num_hidden_layers
            for name, param in self.model.named_parameters():
                if str(n_layers-1) in name:
                    continue
                elif 'classifier' in name:
                    continue
                elif 'pooler' in name:
                    continue
                param.requires_grad = False

# Cell
# ============================================================================
# ATOM INDEX MODELS - Extended models that learn atom position information
# ============================================================================

from simpletransformers.language_modeling.language_modeling_model import LanguageModelingArgs

class SmilesLanguageModelingModelWithAtomIndex(LanguageModelingModel):
    """
    Language Modeling Model with Atom Index and Distance Support.

    This model extends SmilesLanguageModelingModel to use atom index and distance
    information from functional groups during training.
    Input format: 'CN:0,1|d:0,1|...' where CN is the functional group SMILES,
    0,1 are atom indices, and d:0,1 are topological distances.
    """

    def __init__(
        self,
        model_type,
        model_name,
        max_atom_idx=560,
        max_distance=360,
        train_files=None,
        args=None,
        use_cuda=True,
        cuda_device=-1,
        **kwargs,
    ):
        """
        Initialize the Language Modeling Model with Atom Index and Distance support.

        Args:
            model_type: The type of model - 'bert' or 'bert_atom_index'
            model_name: Model name or path to pretrained model directory
            max_atom_idx: Maximum atom index value in the dataset (default: 512)
            max_distance: Maximum topological distance value (default: 256)
            train_files: List of files for training tokenizer
            args: Training arguments dictionary or LanguageModelingArgs
            use_cuda: Use GPU if available
            cuda_device: Specific GPU to use
        """
        self.max_atom_idx = max_atom_idx
        self.max_distance = max_distance

        MODEL_CLASSES = {
            "bert_atom_index": (BertConfig, BertForMaskedLMWithAtomIndex, SmilesTokenizerWithAtomIndex),
            "bert": (BertConfig, BertForMaskedLMWithAtomIndex, SmilesTokenizerWithAtomIndex),
        }

        self.args = self._load_model_args(model_name)

        if isinstance(args, dict):
            self.args.update_from_dict(args)
        elif isinstance(args, LanguageModelingArgs):
            self.args = args

        if "sweep_config" in kwargs:
            self.is_sweeping = True
            sweep_config = kwargs.pop("sweep_config")
            sweep_values = sweep_config_to_sweep_values(sweep_config)
            self.args.update_from_dict(sweep_values)
        else:
            self.is_sweeping = False

        if self.args.manual_seed:
            random.seed(self.args.manual_seed)
            np.random.seed(self.args.manual_seed)
            torch.manual_seed(self.args.manual_seed)
            if self.args.n_gpu > 0:
                torch.cuda.manual_seed_all(self.args.manual_seed)

        if self.args.local_rank != -1:
            logger.info(f"local_rank: {self.args.local_rank}")
            torch.distributed.init_process_group(backend="nccl")
            cuda_device = self.args.local_rank

        if use_cuda:
            if torch.cuda.is_available():
                if cuda_device == -1:
                    self.device = torch.device("cuda")
                else:
                    self.device = torch.device(f"cuda:{cuda_device}")
            else:
                raise ValueError("'use_cuda' set to True when cuda is unavailable.")
        else:
            self.device = "cpu"

        self.results = {}

        if not use_cuda:
            self.args.fp16 = False

        self.args.model_name = model_name
        self.args.model_type = model_type

        config_class, model_class, tokenizer_class = MODEL_CLASSES.get(model_type, MODEL_CLASSES["bert"])
        self.tokenizer_class = tokenizer_class
        new_tokenizer = False

        # Initialize tokenizer with atom index and distance support
        if self.args.vocab_path:
            self.tokenizer = tokenizer_class(
                self.args.vocab_path,
                max_atom_idx=max_atom_idx,
                max_distance=max_distance,
                do_lower_case=False
            )
        elif self.args.tokenizer_name:
            self.tokenizer = tokenizer_class.from_pretrained(
                self.args.tokenizer_name,
                cache_dir=self.args.cache_dir,
                max_atom_idx=max_atom_idx,
                max_distance=max_distance
            )
        elif self.args.model_name:
            self.tokenizer = tokenizer_class.from_pretrained(
                model_name,
                cache_dir=self.args.cache_dir,
                max_atom_idx=max_atom_idx,
                max_distance=max_distance,
                **kwargs
            )
            self.args.tokenizer_name = self.args.model_name
        else:
            if not train_files:
                raise ValueError(
                    "model_name and tokenizer_name are not specified."
                    "You must specify train_files to train a Tokenizer."
                )
            else:
                self.train_tokenizer(train_files)
                new_tokenizer = True

        # Initialize config
        if self.args.config_name:
            self.config = config_class.from_pretrained(self.args.config_name, cache_dir=self.args.cache_dir)
        elif self.args.model_name:
            self.config = config_class.from_pretrained(model_name, cache_dir=self.args.cache_dir, **kwargs)
        else:
            self.config = config_class(**self.args.config, **kwargs)

        # Always update vocab_size to match actual tokenizer size
        # This is important to ensure config.json has correct vocab_size
        self.config.vocab_size = len(self.tokenizer)
        logger.info(f" Vocab size set to {self.config.vocab_size} (from tokenizer)")

        if self.args.block_size <= 0:
            self.args.block_size = min(self.args.max_seq_length, self.tokenizer.model_max_length)
        else:
            self.args.block_size = min(self.args.block_size, self.tokenizer.model_max_length, self.args.max_seq_length)

        # Initialize model with atom index and distance support
        if self.args.model_name:
            self.model = model_class.from_pretrained(
                model_name,
                config=self.config,
                cache_dir=self.args.cache_dir,
                max_atom_idx=max_atom_idx,
                max_distance=max_distance,
                **kwargs,
            )
        else:
            logger.info(" Training language model with atom index and distance from scratch")
            self.model = model_class(config=self.config, max_atom_idx=max_atom_idx, max_distance=max_distance)
            model_to_resize = self.model.module if hasattr(self.model, "module") else self.model
            model_to_resize.bert.embeddings.word_embeddings = torch.nn.Embedding(
                len(self.tokenizer), self.config.hidden_size, padding_idx=self.config.pad_token_id
            )

        if self.args.wandb_project and not wandb_available:
            warnings.warn("wandb_project specified but wandb is not available. Wandb disabled.")
            self.args.wandb_project = None

    def load_and_cache_examples(self, file_path, evaluate=False, no_cache=False, verbose=True, silent=False):
        """
        Override: Load dataset with atom indices, distances, chirality and bond information.

        Returns AtomIndexMLMDataset that provides all embedding information.
        """
        return AtomIndexMLMDataset(
            file_path=file_path,
            tokenizer=self.tokenizer,
            max_length=self.args.block_size,
            mlm_probability=self.args.mlm_probability if hasattr(self.args, 'mlm_probability') else 0.15,
            structure_mask_policy=getattr(self.args, "structure_mask_policy", "zero"),
            mask_replacement_token=getattr(self.args, "mask_replacement_token", "[FG_MASK]"),
            no_cache=no_cache or self.args.no_cache
        )

    def train(
        self, train_dataset, output_dir, show_running_loss=True, eval_file=None, verbose=True, **kwargs,
    ):
        """
        Override: Train with atom indices, distances, chirality and bond embeddings.

        This method passes all embedding information to the model's forward method.
        """
        from torch.nn.utils.rnn import pad_sequence
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            try:
                from tensorboardX import SummaryWriter
            except ImportError:
                SummaryWriter = None
        import math

        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True

        model = self.model
        args = self.args
        tokenizer = self.tokenizer

        def collate_with_atom_indices(batch):
            """Optimized collate function for AtomIndexMLMDataset"""
            result = {key: [] for key in batch[0].keys()}
            for b in batch:
                for key, value in b.items():
                    result[key].append(value)
            for key in result:
                if isinstance(result[key][0], torch.Tensor):
                    result[key] = torch.stack(result[key])
            return result

        tb_writer = SummaryWriter(log_dir=args.tensorboard_dir) if SummaryWriter else None
        train_sampler = RandomSampler(train_dataset)
        num_workers = min(os.cpu_count() or 1, 12)
        train_dataloader = DataLoader(
            train_dataset,
            sampler=train_sampler,
            batch_size=args.train_batch_size,
            collate_fn=collate_with_atom_indices,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2 if num_workers > 0 else None,
        )

        if args.max_steps > 0:
            t_total = args.max_steps
            args.num_train_epochs = (
                args.max_steps // (len(train_dataloader) // args.gradient_accumulation_steps) + 1
            )
        else:
            t_total = len(train_dataloader) // args.gradient_accumulation_steps * args.num_train_epochs

        no_decay = ["bias", "LayerNorm.weight"]
        head_keywords = ("classifier", "pooler")
        atom_feature_keywords = (
            "bert.embeddings.shared_atom_embedding",
            "bert.embeddings.distance_embedding",
            "bert.embeddings.chirality_type_embedding",
            "bert.embeddings.bond_type_embedding",
            "bert.embeddings.bond_stereo_embedding",
        )
        classifier_lr = getattr(args, "classifier_learning_rate", args.learning_rate * 5.0)
        atom_feature_lr = getattr(args, "atom_feature_learning_rate", args.learning_rate * 2.0)

        optimizer_grouped_parameters = []
        for is_no_decay in (False, True):
            decay_value = 0.0 if is_no_decay else args.weight_decay

            backbone_params = []
            atom_feature_params = []
            head_params = []
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                has_no_decay = any(nd in name for nd in no_decay)
                if has_no_decay != is_no_decay:
                    continue

                if any(k in name for k in head_keywords):
                    head_params.append(param)
                elif any(k in name for k in atom_feature_keywords):
                    atom_feature_params.append(param)
                else:
                    backbone_params.append(param)

            if backbone_params:
                optimizer_grouped_parameters.append(
                    {"params": backbone_params, "weight_decay": decay_value, "lr": args.learning_rate}
                )
            if atom_feature_params:
                optimizer_grouped_parameters.append(
                    {"params": atom_feature_params, "weight_decay": decay_value, "lr": atom_feature_lr}
                )
            if head_params:
                optimizer_grouped_parameters.append(
                    {"params": head_params, "weight_decay": decay_value, "lr": classifier_lr}
                )

        warmup_steps = math.ceil(t_total * args.warmup_ratio)
        args.warmup_steps = warmup_steps if args.warmup_steps == 0 else args.warmup_steps

        optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=t_total
        )

        if (
            args.model_name
            and os.path.isfile(os.path.join(args.model_name, "optimizer.pt"))
            and os.path.isfile(os.path.join(args.model_name, "scheduler.pt"))
        ):
            optimizer.load_state_dict(torch.load(os.path.join(args.model_name, "optimizer.pt")))
            scheduler.load_state_dict(torch.load(os.path.join(args.model_name, "scheduler.pt")))

        # Use PyTorch native AMP instead of apex
        scaler = None
        if args.fp16:
            try:
                from torch.cuda.amp import GradScaler, autocast
                scaler = GradScaler()
                logger.info(" Using PyTorch native AMP for fp16 training")
            except ImportError:
                logger.warning(" fp16 requested but torch.cuda.amp not available. Training with fp32.")
                args.fp16 = False

        if args.n_gpu > 1:
            model = torch.nn.DataParallel(model)

        logger.info(" Training started with atom index embeddings")

        global_step = 0
        tr_loss, logging_loss = 0.0, 0.0
        model.zero_grad()
        train_iterator = trange(int(args.num_train_epochs), desc="Epoch", disable=args.silent, mininterval=0)
        epoch_number = 0
        best_eval_metric = None
        best_metric_name = getattr(args, "best_model_metric", None)
        best_metric_greater_is_better = getattr(args, "best_model_metric_greater_is_better", None)
        early_stopping_counter = 0
        steps_trained_in_current_epoch = 0
        epochs_trained = 0

        if args.model_name and os.path.exists(args.model_name):
            try:
                checkpoint_suffix = args.model_name.split("/")[-1].split("-")
                if len(checkpoint_suffix) > 2:
                    checkpoint_suffix = checkpoint_suffix[1]
                else:
                    checkpoint_suffix = checkpoint_suffix[-1]
                global_step = int(checkpoint_suffix)
                epochs_trained = global_step // (len(train_dataloader) // args.gradient_accumulation_steps)
                steps_trained_in_current_epoch = global_step % (
                    len(train_dataloader) // args.gradient_accumulation_steps
                )
                logger.info("   Continuing training from checkpoint, will skip to saved global_step")
                logger.info("   Continuing training from epoch %d", epochs_trained)
                logger.info("   Continuing training from global step %d", global_step)
            except ValueError:
                logger.info("   Starting fine-tuning.")

        if args.evaluate_during_training:
            training_progress_scores = self._create_training_progress_scores(**kwargs)

        if args.wandb_project:
            # Convert args to dict if it's a LanguageModelingArgs object
            args_dict = vars(args) if hasattr(args, '__dict__') else dict(args)
            wandb_kwargs = args.wandb_kwargs if hasattr(args, 'wandb_kwargs') else {}
            wandb.init(project=args.wandb_project, config=args_dict, **wandb_kwargs)
            wandb.watch(self.model)

        model.train()
        for current_epoch in train_iterator:
            if epochs_trained > 0:
                epochs_trained -= 1
                continue

            for step, batch in enumerate(tqdm(train_dataloader, desc="Current iteration", disable=args.silent)):
                if steps_trained_in_current_epoch > 0:
                    steps_trained_in_current_epoch -= 1
                    continue

                batch = {k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

                # === KEY CHANGE: Pass all embedding information to model ===
                if args.fp16 and scaler is not None:
                    from torch.cuda.amp import autocast
                    with autocast():
                        outputs = model(
                            input_ids=batch['input_ids'],
                            attention_mask=batch['attention_mask'],
                            labels=batch['labels'],
                            atom_indices=batch['atom_indices'],
                            atom_mask=batch['atom_mask'],
                            distances=batch['distances'],
                            distance_mask=batch['distance_mask'],
                            chirality_atom_indices=batch['chirality_atom_indices'],
                            chirality_types=batch['chirality_types'],
                            chirality_mask=batch['chirality_mask'],
                            bond_atom1_indices=batch['bond_atom1_indices'],
                            bond_atom2_indices=batch['bond_atom2_indices'],
                            bond_types=batch['bond_types'],
                            bond_stereo_types=batch['bond_stereo_types'],
                            bond_mask=batch['bond_mask'],
                        )
                        loss = outputs.loss if hasattr(outputs, 'loss') else outputs[0]
                else:
                    outputs = model(
                        input_ids=batch['input_ids'],
                        attention_mask=batch['attention_mask'],
                        labels=batch['labels'],
                        atom_indices=batch['atom_indices'],
                        atom_mask=batch['atom_mask'],
                        distances=batch['distances'],
                        distance_mask=batch['distance_mask'],
                        chirality_atom_indices=batch['chirality_atom_indices'],
                        chirality_types=batch['chirality_types'],
                        chirality_mask=batch['chirality_mask'],
                        bond_atom1_indices=batch['bond_atom1_indices'],
                        bond_atom2_indices=batch['bond_atom2_indices'],
                        bond_types=batch['bond_types'],
                        bond_stereo_types=batch['bond_stereo_types'],
                        bond_mask=batch['bond_mask'],
                    )
                    loss = outputs.loss if hasattr(outputs, 'loss') else outputs[0]

                if args.n_gpu > 1:
                    loss = loss.mean()

                current_loss = loss.item()

                if show_running_loss:
                    print("\rRunning loss: %f" % loss, end="")

                if args.gradient_accumulation_steps > 1:
                    loss = loss / args.gradient_accumulation_steps

                if args.fp16 and scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                tr_loss += loss.item()
                if (step + 1) % args.gradient_accumulation_steps == 0:
                    if args.fp16 and scaler is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                        optimizer.step()

                    scheduler.step()
                    model.zero_grad()
                    global_step += 1

                    if args.logging_steps > 0 and global_step % args.logging_steps == 0:
                        if tb_writer:
                            tb_writer.add_scalar("lr", scheduler.get_last_lr()[0], global_step)
                            tb_writer.add_scalar("loss", (tr_loss - logging_loss) / args.logging_steps, global_step)
                        logging_loss = tr_loss
                        if args.wandb_project:
                            wandb.log({
                                "Training loss": current_loss,
                                "lr": scheduler.get_last_lr()[0],
                                "global_step": global_step,
                            })

                    if args.save_steps > 0 and global_step % args.save_steps == 0:
                        output_dir_current = os.path.join(output_dir, "checkpoint-{}".format(global_step))
                        self._save_model(output_dir_current, optimizer, scheduler, model=model)

                    if args.evaluate_during_training and (
                        args.evaluate_during_training_steps > 0
                        and global_step % args.evaluate_during_training_steps == 0
                    ):
                        results = self.eval_model(
                            eval_file,
                            verbose=verbose and args.evaluate_during_training_verbose,
                            silent=True,
                            **kwargs,
                        )
                        if tb_writer:
                            for key, value in results.items():
                                tb_writer.add_scalar("eval_{}".format(key), value, global_step)

                        output_dir_current = os.path.join(output_dir, "checkpoint-{}".format(global_step))

                        if args.save_eval_checkpoints:
                            self._save_model(output_dir_current, optimizer, scheduler, model=model, results=results)

                        training_progress_scores["global_step"].append(global_step)
                        training_progress_scores["train_loss"].append(current_loss)
                        for key in results:
                            training_progress_scores[key].append(results[key])
                        report = pd.DataFrame(training_progress_scores)
                        report.to_csv(
                            os.path.join(args.output_dir, "training_progress_scores.csv"), index=False,
                        )

                        if args.wandb_project:
                            wandb.log(self._get_last_metrics(training_progress_scores))

                        if not best_eval_metric:
                            best_eval_metric = results[args.early_stopping_metric]
                            self._save_model(
                                args.best_model_dir, optimizer, scheduler, model=model, results=results
                            )
                        if best_eval_metric and args.early_stopping_metric_minimize:
                            if results[args.early_stopping_metric] - best_eval_metric < args.early_stopping_delta:
                                best_eval_metric = results[args.early_stopping_metric]
                                self._save_model(
                                    args.best_model_dir, optimizer, scheduler, model=model, results=results
                                )
                                early_stopping_counter = 0
                            else:
                                if args.use_early_stopping:
                                    if early_stopping_counter < args.early_stopping_patience:
                                        early_stopping_counter += 1
                                        if verbose:
                                            logger.info(f" No improvement in {args.early_stopping_metric}")
                                            logger.info(f" Current step: {early_stopping_counter}")
                                            logger.info(f" Early stopping patience: {args.early_stopping_patience}")
                                    else:
                                        if verbose:
                                            logger.info(f" Patience of {args.early_stopping_patience} steps reached.")
                                            logger.info(" Training terminated.")
                                            train_iterator.close()
                                        return global_step, tr_loss / global_step
                        else:
                            if results[args.early_stopping_metric] - best_eval_metric > args.early_stopping_delta:
                                best_eval_metric = results[args.early_stopping_metric]
                                self._save_model(
                                    args.best_model_dir, optimizer, scheduler, model=model, results=results
                                )
                                early_stopping_counter = 0
                            else:
                                if args.use_early_stopping:
                                    if early_stopping_counter < args.early_stopping_patience:
                                        early_stopping_counter += 1
                                        if verbose:
                                            logger.info(f" No improvement in {args.early_stopping_metric}")
                                            logger.info(f" Current step: {early_stopping_counter}")
                                            logger.info(f" Early stopping patience: {args.early_stopping_patience}")
                                    else:
                                        if verbose:
                                            logger.info(f" Patience of {args.early_stopping_patience} steps reached.")
                                            logger.info(" Training terminated.")
                                            train_iterator.close()
                                        return global_step, tr_loss / global_step

                if args.max_steps > 0 and global_step > args.max_steps:
                    return global_step, tr_loss / global_step

            epoch_number += 1
            output_dir_current = os.path.join(output_dir, "checkpoint-{}-epoch-{}".format(global_step, epoch_number))

            if args.save_model_every_epoch or args.evaluate_during_training:
                os.makedirs(output_dir_current, exist_ok=True)

            if args.save_model_every_epoch:
                self._save_model(output_dir_current, optimizer, scheduler, model=model)

            if args.evaluate_during_training:
                results = self.eval_model(
                    eval_file, verbose=verbose and args.evaluate_during_training_verbose, silent=True, **kwargs
                )
                self._save_model(output_dir_current, optimizer, scheduler, results=results)

                training_progress_scores["global_step"].append(global_step)
                training_progress_scores["train_loss"].append(current_loss)
                for key in results:
                    training_progress_scores[key].append(results[key])
                report = pd.DataFrame(training_progress_scores)
                report.to_csv(os.path.join(args.output_dir, "training_progress_scores.csv"), index=False)

                if args.wandb_project:
                    wandb.log(self._get_last_metrics(training_progress_scores))

                if not best_eval_metric:
                    best_eval_metric = results[args.early_stopping_metric]
                    self._save_model(args.best_model_dir, optimizer, scheduler, model=model, results=results)
                if best_eval_metric and args.early_stopping_metric_minimize:
                    if results[args.early_stopping_metric] - best_eval_metric < args.early_stopping_delta:
                        best_eval_metric = results[args.early_stopping_metric]
                        self._save_model(args.best_model_dir, optimizer, scheduler, model=model, results=results)
                        early_stopping_counter = 0
                    else:
                        if args.use_early_stopping and args.early_stopping_consider_epochs:
                            if early_stopping_counter < args.early_stopping_patience:
                                early_stopping_counter += 1
                                if verbose:
                                    logger.info(f" No improvement in {args.early_stopping_metric}")
                                    logger.info(f" Current step: {early_stopping_counter}")
                                    logger.info(f" Early stopping patience: {args.early_stopping_patience}")
                            else:
                                if verbose:
                                    logger.info(f" Patience of {args.early_stopping_patience} steps reached")
                                    logger.info(" Training terminated.")
                                    train_iterator.close()
                                return global_step, tr_loss / global_step
                else:
                    if results[args.early_stopping_metric] - best_eval_metric > args.early_stopping_delta:
                        best_eval_metric = results[args.early_stopping_metric]
                        self._save_model(args.best_model_dir, optimizer, scheduler, model=model, results=results)
                        early_stopping_counter = 0
                    else:
                        if args.use_early_stopping and args.early_stopping_consider_epochs:
                            if early_stopping_counter < args.early_stopping_patience:
                                early_stopping_counter += 1
                                if verbose:
                                    logger.info(f" No improvement in {args.early_stopping_metric}")
                                    logger.info(f" Current step: {early_stopping_counter}")
                                    logger.info(f" Early stopping patience: {args.early_stopping_patience}")
                            else:
                                if verbose:
                                    logger.info(f" Patience of {args.early_stopping_patience} steps reached")
                                    logger.info(" Training terminated.")
                                    train_iterator.close()
                                return global_step, tr_loss / global_step

            if args.max_steps > 0 and global_step > args.max_steps:
                return global_step, tr_loss / global_step

        return global_step, tr_loss / global_step

    def evaluate(self, eval_dataset, output_dir, multi_label=False, prefix="", verbose=True, silent=False, **kwargs):
        """
        Override: Evaluate with atom index embeddings.
        """
        model = self.model
        args = self.args
        eval_output_dir = output_dir

        results = {}

        def collate_with_atom_indices(batch):
            result = {key: [] for key in batch[0].keys()}
            for b in batch:
                for key, value in b.items():
                    result[key].append(value)
            for key in result:
                if isinstance(result[key][0], torch.Tensor):
                    result[key] = torch.stack(result[key])
            return result

        eval_sampler = SequentialSampler(eval_dataset)
        num_workers = min(os.cpu_count() or 1, 12)
        eval_dataloader = DataLoader(
            eval_dataset,
            sampler=eval_sampler,
            batch_size=args.eval_batch_size,
            collate_fn=collate_with_atom_indices,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2 if num_workers > 0 else None,
        )

        if args.n_gpu > 1:
            model = torch.nn.DataParallel(model)

        eval_loss = 0.0
        nb_eval_steps = 0
        model.eval()

        for batch in tqdm(eval_dataloader, disable=args.silent or silent):
            batch = {k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

            with torch.no_grad():
                outputs = model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    labels=batch['labels'],
                    atom_indices=batch['atom_indices'],
                    atom_mask=batch['atom_mask'],
                    distances=batch['distances'],
                    distance_mask=batch['distance_mask'],
                    chirality_atom_indices=batch['chirality_atom_indices'],
                    chirality_types=batch['chirality_types'],
                    chirality_mask=batch['chirality_mask'],
                    bond_atom1_indices=batch['bond_atom1_indices'],
                    bond_atom2_indices=batch['bond_atom2_indices'],
                    bond_types=batch['bond_types'],
                    bond_stereo_types=batch['bond_stereo_types'],
                    bond_mask=batch['bond_mask'],
                )
                lm_loss = outputs.loss if hasattr(outputs, 'loss') else outputs[0]
                eval_loss += lm_loss.mean().item()
            nb_eval_steps += 1

        eval_loss = eval_loss / nb_eval_steps
        perplexity = torch.exp(torch.tensor(eval_loss))

        results["eval_loss"] = eval_loss
        results["perplexity"] = perplexity

        output_eval_file = os.path.join(eval_output_dir, "eval_results.txt")
        with open(output_eval_file, "w") as writer:
            for key in sorted(results.keys()):
                writer.write("{} = {}\n".format(key, str(results[key])))

        return results

    def _save_model(self, output_dir, optimizer=None, scheduler=None, model=None, results=None):
        """Save model to output_dir"""
        import json
        os.makedirs(output_dir, exist_ok=True)

        if model:
            model_to_save = model.module if hasattr(model, "module") else model
            model_to_save.save_pretrained(output_dir)
            self.tokenizer.save_pretrained(output_dir)

            # Save args as both bin and json
            args_to_save = vars(self.args) if hasattr(self.args, '__dict__') else dict(self.args)
            torch.save(args_to_save, os.path.join(output_dir, "training_args.bin"))

            if optimizer:
                torch.save(optimizer.state_dict(), os.path.join(output_dir, "optimizer.pt"))
            if scheduler:
                torch.save(scheduler.state_dict(), os.path.join(output_dir, "scheduler.pt"))
            self._save_model_args(output_dir)

        if results:
            output_eval_file = os.path.join(output_dir, "eval_results.txt")
            with open(output_eval_file, "w") as writer:
                for key in sorted(results.keys()):
                    writer.write("{} = {}\n".format(key, str(results[key])))

    def _save_model_args(self, output_dir):
        """Save model args to json"""
        import json
        os.makedirs(output_dir, exist_ok=True)
        args_to_save = vars(self.args) if hasattr(self.args, '__dict__') else dict(self.args)
        with open(os.path.join(output_dir, "model_args.json"), "w") as f:
            json.dump(args_to_save, f, default=str)

    def _create_training_progress_scores(self, **kwargs):
        """Create training progress scores dict"""
        extra_metrics = {key: [] for key in kwargs}
        training_progress_scores = {
            "global_step": [],
            "perplexity": [],
            "eval_loss": [],
            "train_loss": [],
            **extra_metrics,
        }
        return training_progress_scores

    def _get_last_metrics(self, metric_values):
        """Get last metrics from training progress"""
        return {metric: values[-1] for metric, values in metric_values.items()}


def _tokenize_worker(text):
    """Worker function to pre-tokenize SMILES using RDKit info"""
    try:
        from .._core.fg import get_atom_env_for_rxn
        # Get atom environments and join them into a space-separated string
        raw_tokens = get_atom_env_for_rxn(text)
        return ' '.join(raw_tokens)
    except Exception as e:
        logger.error(f"Error tokenizing {text}: {e}")
        return text

class AtomIndexMLMDataset(Dataset):
    """
    Dataset for MLM training with atom indices, distances, chirality and bond information.
    """

    def __init__(
        self,
        file_path,
        tokenizer,
        max_length=256,
        mlm_probability=0.15,
        structure_mask_policy="zero",
        mask_replacement_token="[FG_MASK]",
        no_cache=False,
        num_workers=None,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mlm_probability = mlm_probability
        self.structure_mask_policy = structure_mask_policy

        tokenized_path = file_path + ".tokenized"

        if os.path.exists(tokenized_path) and not no_cache:
            logger.info(f" Loading pre-tokenized data from {tokenized_path}")
            with open(tokenized_path, 'r') as f:
                self.data = [line.strip() for line in f if line.strip()]
        else:
            with open(file_path, 'r') as f:
                raw_data = [line.strip() for line in f if line.strip()]

            logger.info(f" Loaded {len(raw_data)} raw samples from {file_path}")

            if not no_cache:
                logger.info(f" Pre-tokenizing dataset (using {num_workers or 'default'} workers)...")
                from multiprocessing import Pool, cpu_count
                if num_workers is None:
                    num_workers = min(cpu_count(), 16)

                with Pool(processes=num_workers) as p:
                    self.data = list(tqdm(p.imap(_tokenize_worker, raw_data), total=len(raw_data), desc="Pre-tokenizing"))

                try:
                    with open(tokenized_path, 'w') as f:
                        for line in self.data:
                            f.write(line + '\n')
                    logger.info(f" Saved pre-tokenized data to {tokenized_path}")
                except Exception as e:
                    logger.warning(f" Failed to save tokenized cache: {e}")
            else:
                self.data = raw_data

        replacement_id = tokenizer.convert_tokens_to_ids(mask_replacement_token)
        if replacement_id is None or replacement_id == tokenizer.unk_token_id:
            replacement_id = tokenizer.mask_token_id
        self.mask_token_id = replacement_id
        self.pad_token_id = tokenizer.pad_token_id
        self.cls_token_id = tokenizer.cls_token_id
        self.sep_token_id = tokenizer.sep_token_id

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text = self.data[idx]

        # This will be very fast if text is already in "TOKEN:indices|d:dist" format
        encoding = self.tokenizer.encode_with_atom_indices_and_distances(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors=None
        )

        input_ids = torch.as_tensor(encoding['input_ids'], dtype=torch.long)
        attention_mask = torch.as_tensor(encoding['attention_mask'], dtype=torch.long)
        atom_indices = torch.as_tensor(encoding['atom_indices'], dtype=torch.long)
        atom_mask = torch.as_tensor(encoding['atom_mask'], dtype=torch.long)
        distances = torch.as_tensor(encoding['distances'], dtype=torch.long)
        distance_mask = torch.as_tensor(encoding['distance_mask'], dtype=torch.long)
        chirality_atom_indices = torch.as_tensor(encoding['chirality_atom_indices'], dtype=torch.long)
        chirality_types = torch.as_tensor(encoding['chirality_types'], dtype=torch.long)
        chirality_mask = torch.as_tensor(encoding['chirality_mask'], dtype=torch.long)
        bond_atom1_indices = torch.as_tensor(encoding['bond_atom1_indices'], dtype=torch.long)
        bond_atom2_indices = torch.as_tensor(encoding['bond_atom2_indices'], dtype=torch.long)
        bond_types = torch.as_tensor(encoding['bond_types'], dtype=torch.long)
        bond_stereo_types = torch.as_tensor(encoding['bond_stereo_types'], dtype=torch.long)
        bond_mask = torch.as_tensor(encoding['bond_mask'], dtype=torch.long)

        labels = input_ids.clone()
        labels = input_ids.clone()

        # Get maskable positions (exclude special tokens and padding)
        probability_matrix = torch.full(labels.shape, self.mlm_probability)
        special_tokens_mask = self._get_special_tokens_mask(input_ids)
        probability_matrix.masked_fill_(special_tokens_mask, value=0.0)
        probability_matrix.masked_fill_(attention_mask == 0, value=0.0)

        # Randomly select masked positions
        masked_indices = torch.bernoulli(probability_matrix).bool()
        labels[~masked_indices] = -100  # Only compute loss on masked tokens

        if self.structure_mask_policy == "zero":
            self._zero_structural_features(
                masked_indices,
                atom_indices,
                atom_mask,
                distances,
                distance_mask,
                chirality_atom_indices,
                chirality_types,
                chirality_mask,
                bond_atom1_indices,
                bond_atom2_indices,
                bond_types,
                bond_stereo_types,
                bond_mask,
            )
        elif self.structure_mask_policy not in ("keep", None):
            raise ValueError(
                f"Unknown structure_mask_policy={self.structure_mask_policy!r}; "
                "expected 'zero' or 'keep'."
            )

        # 80% replace with [MASK]
        indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
        input_ids[indices_replaced] = self.mask_token_id

        # 10% replace with random token
        indices_random = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked_indices & ~indices_replaced
        random_words = torch.randint(len(self.tokenizer), labels.shape, dtype=torch.long)
        input_ids[indices_random] = random_words[indices_random]

        # Remaining 10% unchanged

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'atom_indices': atom_indices,
            'atom_mask': atom_mask,
            'distances': distances,
            'distance_mask': distance_mask,
            'chirality_atom_indices': chirality_atom_indices,
            'chirality_types': chirality_types,
            'chirality_mask': chirality_mask,
            'bond_atom1_indices': bond_atom1_indices,
            'bond_atom2_indices': bond_atom2_indices,
            'bond_types': bond_types,
            'bond_stereo_types': bond_stereo_types,
            'bond_mask': bond_mask,
        }

    @staticmethod
    def _zero_structural_features(
        masked_indices,
        atom_indices,
        atom_mask,
        distances,
        distance_mask,
        chirality_atom_indices,
        chirality_types,
        chirality_mask,
        bond_atom1_indices,
        bond_atom2_indices,
        bond_types,
        bond_stereo_types,
        bond_mask,
    ):
        """Remove same-position structural information for MLM prediction targets."""
        atom_indices[masked_indices] = 0
        atom_mask[masked_indices] = 0
        distances[masked_indices] = 0
        distance_mask[masked_indices] = 0
        chirality_atom_indices[masked_indices] = 0
        chirality_types[masked_indices] = 0
        chirality_mask[masked_indices] = 0
        bond_atom1_indices[masked_indices] = 0
        bond_atom2_indices[masked_indices] = 0
        bond_types[masked_indices] = 0
        bond_stereo_types[masked_indices] = 0
        bond_mask[masked_indices] = 0

    def _get_special_tokens_mask(self, input_ids):
        """Get mask for special tokens"""
        special_tokens = {
            self.cls_token_id,
            self.sep_token_id,
            self.pad_token_id,
        }
        # Also add . and >> if they exist in vocab
        try:
            dot_id = self.tokenizer.convert_tokens_to_ids('.')
            if dot_id is not None:
                special_tokens.add(dot_id)
        except:
            pass
        try:
            arrow_id = self.tokenizer.convert_tokens_to_ids('>>')
            if arrow_id is not None:
                special_tokens.add(arrow_id)
        except:
            pass

        mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for tok_id in special_tokens:
            if tok_id is not None:
                mask |= (input_ids == tok_id)
        return mask


class AtomIndexClassificationDataset(Dataset):
    """
    Dataset for Classification training with atom indices, distances, chirality and bond information.
    """

    def __init__(self, data, tokenizer, label_map, max_length=256, multi_label=False, no_cache=False, num_workers=None):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label_map = label_map
        self.multi_label = multi_label

        # Handle file paths for data to allow caching
        if isinstance(data, str) and os.path.exists(data):
            file_path = data
            tokenized_path = file_path + ".tokenized"

            if os.path.exists(tokenized_path) and not no_cache:
                logger.info(f" Loading pre-tokenized classification data from {tokenized_path}")
                df = pd.read_csv(file_path) # Need to read labels anyway
                with open(tokenized_path, 'r') as f:
                    self.examples = [line.strip() for line in f if line.strip()]
                self.labels = df.iloc[:, 1].tolist()
            else:
                df = pd.read_csv(file_path)
                raw_examples = df.iloc[:, 0].astype(str).tolist()
                self.labels = df.iloc[:, 1].tolist()

                logger.info(f" Pre-tokenizing {len(raw_examples)} samples...")
                from multiprocessing import Pool, cpu_count
                num_workers = num_workers or min(cpu_count(), 16)
                with Pool(processes=num_workers) as p:
                    self.examples = list(tqdm(p.imap(_tokenize_worker, raw_examples), total=len(raw_examples), desc="Pre-tokenizing"))

                if not no_cache:
                    try:
                        with open(tokenized_path, 'w') as f:
                            for line in self.examples:
                                f.write(line + '\n')
                        logger.info(f" Saved tokenized cache for classification to {tokenized_path}")
                    except Exception as e:
                        logger.warning(f" Failed to save classification cache: {e}")
        else:
            # Traditional format handling
            if isinstance(data, pd.DataFrame):
                if "text" in data.columns:
                    raw_examples = data["text"].astype(str).tolist()
                    self.labels = data["labels"].tolist()
                else:
                    raw_examples = data.iloc[:, 0].astype(str).tolist()
                    self.labels = data.iloc[:, 1].tolist()
            elif isinstance(data, tuple) and len(data) == 2:
                raw_examples = [str(x) for x in data[0]]
                self.labels = data[1].tolist() if hasattr(data[1], 'tolist') else list(data[1])
            elif isinstance(data, (list, tuple)) and len(data) > 0 and isinstance(data[0], (list, tuple)):
                raw_examples = [str(entry[0]) for entry in data]
                self.labels = [entry[1] for entry in data]
            else:
                raw_examples = []
                self.labels = []
                for entry in data:
                    if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                        raw_examples.append(str(entry[0]))
                        self.labels.append(entry[1])
                    elif isinstance(entry, str):
                        raw_examples.append(entry)
                        self.labels.append(0)

            # Parallelize for in-memory data as well
            if raw_examples:
                logger.info(f" Pre-tokenizing {len(raw_examples)} in-memory samples...")
                from multiprocessing import Pool, cpu_count
                num_workers = num_workers or min(cpu_count(), 16)
                with Pool(processes=num_workers) as p:
                    self.examples = list(tqdm(p.imap(_tokenize_worker, raw_examples), total=len(raw_examples), desc="Pre-tokenizing"))
            else:
                self.examples = []


    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        text = self.examples[idx]
        label = self.labels[idx]

        # Encode
        encoding = self.tokenizer.encode_with_atom_indices_and_distances(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors=None
        )

        input_ids = torch.as_tensor(encoding['input_ids'], dtype=torch.long)
        attention_mask = torch.as_tensor(encoding['attention_mask'], dtype=torch.long)
        atom_indices = torch.as_tensor(encoding['atom_indices'], dtype=torch.long)
        atom_mask = torch.as_tensor(encoding['atom_mask'], dtype=torch.long)
        distances = torch.as_tensor(encoding['distances'], dtype=torch.long)
        distance_mask = torch.as_tensor(encoding['distance_mask'], dtype=torch.long)
        chirality_atom_indices = torch.as_tensor(encoding['chirality_atom_indices'], dtype=torch.long)
        chirality_types = torch.as_tensor(encoding['chirality_types'], dtype=torch.long)
        chirality_mask = torch.as_tensor(encoding['chirality_mask'], dtype=torch.long)
        bond_atom1_indices = torch.as_tensor(encoding['bond_atom1_indices'], dtype=torch.long)
        bond_atom2_indices = torch.as_tensor(encoding['bond_atom2_indices'], dtype=torch.long)
        bond_types = torch.as_tensor(encoding['bond_types'], dtype=torch.long)
        bond_stereo_types = torch.as_tensor(encoding['bond_stereo_types'], dtype=torch.long)
        bond_mask = torch.as_tensor(encoding['bond_mask'], dtype=torch.long)

        if self.multi_label:
             label_tensor = torch.as_tensor(label, dtype=torch.float)
        else:
             if self.label_map and label in self.label_map:
                 label_id = self.label_map[label]
             else:
                 try:
                    label_id = int(label)
                 except:
                    label_id = 0
             label_tensor = torch.as_tensor(label_id, dtype=torch.long)

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': label_tensor,
            'atom_indices': atom_indices,
            'atom_mask': atom_mask,
            'distances': distances,
            'distance_mask': distance_mask,
            'chirality_atom_indices': chirality_atom_indices,
            'chirality_types': chirality_types,
            'chirality_mask': chirality_mask,
            'bond_atom1_indices': bond_atom1_indices,
            'bond_atom2_indices': bond_atom2_indices,
            'bond_types': bond_types,
            'bond_stereo_types': bond_stereo_types,
            'bond_mask': bond_mask,
        }


class SmilesClassificationModelWithAtomIndex(ClassificationModel):
    """
    Classification Model with Atom Index and Distance Support.

    This model extends SmilesClassificationModel to use atom index and distance

    information for classification tasks like reaction type prediction.
    """

    def __init__(
        self,
        model_type,
        model_name,
        max_atom_idx=560,# 600
        max_distance=360, # 400
        tokenizer_type=None,
        tokenizer_name=None,
        num_labels=None,
        weight=None,
        args=None,
        use_cuda=True,
        cuda_device=-1,
        freeze_encoder=False,
        freeze_all_but_one=False,
        **kwargs,
    ):
        """
        Initialize the Classification Model with Atom Index and Distance support.

        Args:
            model_type: Model type ('bert' or 'bert_atom_index')
            model_name: Model name or path
            max_atom_idx: Maximum atom index value (default: 512)
            max_distance: Maximum distance value (default: 256)
            ...
        """
        self.max_atom_idx = max_atom_idx
        self.max_distance = max_distance

        MODEL_CLASSES = {
            "bert_atom_index": (BertConfig, BertForSequenceClassificationWithAtomIndex, SmilesTokenizerWithAtomIndex),
            "bert": (BertConfig, BertForSequenceClassificationWithAtomIndex, SmilesTokenizerWithAtomIndex),
        }

        if model_type not in MODEL_CLASSES.keys():
            raise NotImplementedError(f"Currently implemented: {MODEL_CLASSES.keys()}")

        self.args = self._load_model_args(model_name)

        if isinstance(args, dict):
            self.args.update_from_dict(args)
        elif isinstance(args, ClassificationArgs):
            self.args = args

        if self.args.thread_count:
            torch.set_num_threads(self.args.thread_count)

        if "sweep_config" in kwargs:
            self.is_sweeping = True
            sweep_config = kwargs.pop("sweep_config")
            sweep_values = sweep_config_to_sweep_values(sweep_config)
            self.args.update_from_dict(sweep_values)
        else:
            self.is_sweeping = False

        if self.args.manual_seed:
            random.seed(self.args.manual_seed)
            np.random.seed(self.args.manual_seed)
            torch.manual_seed(self.args.manual_seed)
            if self.args.n_gpu > 0:
                torch.cuda.manual_seed_all(self.args.manual_seed)

        if self.args.labels_list:
            if num_labels:
                assert num_labels == len(self.args.labels_list)
            if self.args.labels_map:
                try:
                    assert list(self.args.labels_map.keys()) == self.args.labels_list
                except AssertionError:
                    assert [
                        int(key) for key in list(self.args.labels_map.keys())
                    ] == self.args.labels_list
                    self.args.labels_map = {
                        int(key): value for key, value in self.args.labels_map.items()
                    }
            else:
                self.args.labels_map = {
                    label: i for i, label in enumerate(self.args.labels_list)
                }
        else:
            len_labels_list = 2 if not num_labels else num_labels
            self.args.labels_list = [i for i in range(len_labels_list)]

        config_class, model_class, tokenizer_class = MODEL_CLASSES[model_type]

        if tokenizer_type is not None:
            if isinstance(tokenizer_type, str):
                _, _, tokenizer_class = MODEL_CLASSES[tokenizer_type]
            else:
                tokenizer_class = tokenizer_type

        if num_labels:
            self.config = config_class.from_pretrained(
                model_name, num_labels=num_labels, **self.args.config
            )
            self.num_labels = num_labels
        else:
            self.config = config_class.from_pretrained(model_name, **self.args.config)
            self.num_labels = self.config.num_labels
        # V1 default: use CLS token features for classification head.
        if not hasattr(self.config, "use_pooler_for_classification"):
            self.config.use_pooler_for_classification = False

        self.weight = weight

        if use_cuda:
            if torch.cuda.is_available():
                if cuda_device == -1:
                    self.device = torch.device("cuda")
                else:
                    self.device = torch.device(f"cuda:{cuda_device}")
            else:
                raise ValueError("'use_cuda' set to True when cuda is unavailable.")
        else:
            self.device = "cpu"

        # Initialize model with atom index and distance support
        if self.weight:
            self.model = model_class.from_pretrained(
                model_name,
                config=self.config,
                max_atom_idx=max_atom_idx,
                max_distance=max_distance,
                weight=torch.Tensor(self.weight).to(self.device),
                **kwargs,
            )
        else:
            self.model = model_class.from_pretrained(
                model_name,
                config=self.config,
                max_atom_idx=max_atom_idx,
                max_distance=max_distance,
                **kwargs
            )

        self.results = {}

        if not use_cuda:
            self.args.fp16 = False

        if self.args.fp16:
            try:
                from torch.cuda import amp
            except AttributeError:
                raise AttributeError("fp16 requires Pytorch >= 1.6.")

        if tokenizer_name is None:
            tokenizer_name = model_name

        self.tokenizer = tokenizer_class.from_pretrained(
            tokenizer_name,
            do_lower_case=self.args.do_lower_case,
            max_atom_idx=max_atom_idx,
            max_distance=max_distance,
            **kwargs
        )

        if self.args.special_tokens_list:
            self.tokenizer.add_tokens(
                self.args.special_tokens_list, special_tokens=True
            )
            self.model.resize_token_embeddings(len(self.tokenizer))

        self.args.model_name = model_name
        self.args.model_type = model_type
        self.args.tokenizer_name = tokenizer_name
        self.args.tokenizer_type = tokenizer_type

        if self.args.wandb_project and not wandb_available:
            warnings.warn("wandb_project specified but wandb is not available.")
            self.args.wandb_project = None

        if freeze_encoder:
            for name, param in self.model.named_parameters():
                if 'classifier' in name:
                    continue
                param.requires_grad = False
        elif freeze_all_but_one:
            n_layers = self.model.config.num_hidden_layers
            for name, param in self.model.named_parameters():
                if str(n_layers-1) in name:
                    continue
                elif 'classifier' in name:
                    continue
                elif 'pooler' in name:
                    continue
                param.requires_grad = False

    def load_and_cache_examples(self, examples, evaluate=False, no_cache=False, multi_label=False, verbose=True, silent=False):
        """
        Override: Load dataset with atom indices, distances, chirality and bond information.
        """
        return AtomIndexClassificationDataset(
            data=examples,
            tokenizer=self.tokenizer,
            label_map=self.args.labels_map,
            max_length=self.args.max_seq_length,
            multi_label=multi_label,
            no_cache=no_cache or self.args.no_cache
        )

    def train_model(
        self, train_df, multi_label=False, output_dir=None, show_running_loss=True,
        eval_df=None, verbose=True, **kwargs
    ):
        """
        Override: Train with atom indices, distances, chirality and bond embeddings.
        """
        if output_dir is None:
            output_dir = self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        # Create dataset
        train_dataset = self.load_and_cache_examples(train_df, multi_label=multi_label)

        # Train
        global_step, tr_loss = self.train(
            train_dataset, output_dir, show_running_loss=show_running_loss,
            eval_df=eval_df, multi_label=multi_label, verbose=verbose, **kwargs
        )

        # Save final model
        self._save_model(output_dir, model=self.model)

        logger.info(f" Training complete. Saved model to {output_dir}")

        return global_step, tr_loss

    def train(
        self, train_dataset, output_dir, show_running_loss=True, eval_df=None,
        multi_label=False, verbose=True, **kwargs,
    ):
        """
        Override: Train with atom indices, distances, chirality and bond embeddings.
        """
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True

        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            try:
                from tensorboardX import SummaryWriter
            except ImportError:
                SummaryWriter = None

        model = self.model
        args = self.args

        def collate_with_atom_indices(batch):
            result = {key: [] for key in batch[0].keys()}
            for b in batch:
                for key, value in b.items():
                    result[key].append(value)
            for key in result:
                if isinstance(result[key][0], torch.Tensor):
                    result[key] = torch.stack(result[key])
            return result

        tb_writer = SummaryWriter(log_dir=args.tensorboard_dir) if SummaryWriter and hasattr(args, 'tensorboard_dir') else None
        train_sampler = RandomSampler(train_dataset)
        num_workers = min(os.cpu_count() or 1, 12)
        train_dataloader = DataLoader(
            train_dataset,
            sampler=train_sampler,
            batch_size=args.train_batch_size,
            collate_fn=collate_with_atom_indices,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2 if num_workers > 0 else None,
        )

        if args.max_steps > 0:
            t_total = args.max_steps
            args.num_train_epochs = (
                args.max_steps // (len(train_dataloader) // args.gradient_accumulation_steps) + 1
            )
        else:
            t_total = len(train_dataloader) // args.gradient_accumulation_steps * args.num_train_epochs

        no_decay = ["bias", "LayerNorm.weight"]
        head_keywords = ("classifier", "pooler")
        atom_feature_keywords = (
            "bert.embeddings.shared_atom_embedding",
            "bert.embeddings.distance_embedding",
            "bert.embeddings.chirality_type_embedding",
            "bert.embeddings.bond_type_embedding",
            "bert.embeddings.bond_stereo_embedding",
        )
        classifier_lr = getattr(args, "classifier_learning_rate", args.learning_rate * 5.0)
        atom_feature_lr = getattr(args, "atom_feature_learning_rate", args.learning_rate * 2.0)

        optimizer_grouped_parameters = []
        for is_no_decay in (False, True):
            decay_value = 0.0 if is_no_decay else args.weight_decay

            backbone_params = []
            atom_feature_params = []
            head_params = []
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                has_no_decay = any(nd in name for nd in no_decay)
                if has_no_decay != is_no_decay:
                    continue

                if any(k in name for k in head_keywords):
                    head_params.append(param)
                elif any(k in name for k in atom_feature_keywords):
                    atom_feature_params.append(param)
                else:
                    backbone_params.append(param)

            if backbone_params:
                optimizer_grouped_parameters.append(
                    {"params": backbone_params, "weight_decay": decay_value, "lr": args.learning_rate}
                )
            if atom_feature_params:
                optimizer_grouped_parameters.append(
                    {"params": atom_feature_params, "weight_decay": decay_value, "lr": atom_feature_lr}
                )
            if head_params:
                optimizer_grouped_parameters.append(
                    {"params": head_params, "weight_decay": decay_value, "lr": classifier_lr}
                )

        warmup_steps = math.ceil(t_total * args.warmup_ratio)
        args.warmup_steps = warmup_steps if args.warmup_steps == 0 else args.warmup_steps

        optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=t_total
        )

        # Use PyTorch native AMP
        scaler = None
        if args.fp16:
            try:
                from torch.cuda.amp import GradScaler, autocast
                scaler = GradScaler()
                logger.info(" Using PyTorch native AMP for fp16 training")
            except ImportError:
                logger.warning(" fp16 requested but torch.cuda.amp not available.")
                args.fp16 = False

        if args.n_gpu > 1:
            model = torch.nn.DataParallel(model)

        model.to(self.device)
        logger.info(" Training classification model with atom index embeddings")

        global_step = 0
        tr_loss, logging_loss = 0.0, 0.0
        model.zero_grad()
        train_iterator = trange(int(args.num_train_epochs), desc="Epoch", disable=args.silent, mininterval=0)
        best_eval_metric = None
        best_metric_name = getattr(args, "best_model_metric", None)
        best_metric_greater_is_better = getattr(args, "best_model_metric_greater_is_better", None)
        early_stopping_counter = 0

        if args.evaluate_during_training and eval_df is not None:
            training_progress_scores = {
                "global_step": [],
                "train_loss": [],
                "eval_loss": [],
                **{key: [] for key in kwargs}
            }

        model.train()
        for current_epoch in train_iterator:
            model.train()
            epoch_start_tr_loss = tr_loss
            for step, batch in enumerate(tqdm(train_dataloader, desc="Current iteration", disable=args.silent)):
                batch = {k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

                # Forward pass with all embeddings
                if args.fp16 and scaler is not None:
                    from torch.cuda.amp import autocast
                    with autocast():
                        outputs = model(
                            input_ids=batch['input_ids'],
                            attention_mask=batch['attention_mask'],
                            labels=batch['labels'],
                            atom_indices=batch['atom_indices'],
                            atom_mask=batch['atom_mask'],
                            distances=batch['distances'],
                            distance_mask=batch['distance_mask'],
                            chirality_atom_indices=batch['chirality_atom_indices'],
                            chirality_types=batch['chirality_types'],
                            chirality_mask=batch['chirality_mask'],
                            bond_atom1_indices=batch['bond_atom1_indices'],
                            bond_atom2_indices=batch['bond_atom2_indices'],
                            bond_types=batch['bond_types'],
                            bond_stereo_types=batch['bond_stereo_types'],
                            bond_mask=batch['bond_mask'],
                        )
                        loss = outputs.loss if hasattr(outputs, 'loss') else outputs[0]
                else:
                    outputs = model(
                        input_ids=batch['input_ids'],
                        attention_mask=batch['attention_mask'],
                        labels=batch['labels'],
                        atom_indices=batch['atom_indices'],
                        atom_mask=batch['atom_mask'],
                        distances=batch['distances'],
                        distance_mask=batch['distance_mask'],
                        chirality_atom_indices=batch['chirality_atom_indices'],
                        chirality_types=batch['chirality_types'],
                        chirality_mask=batch['chirality_mask'],
                        bond_atom1_indices=batch['bond_atom1_indices'],
                        bond_atom2_indices=batch['bond_atom2_indices'],
                        bond_types=batch['bond_types'],
                        bond_stereo_types=batch['bond_stereo_types'],
                        bond_mask=batch['bond_mask'],
                    )
                    loss = outputs.loss if hasattr(outputs, 'loss') else outputs[0]

                if args.n_gpu > 1:
                    loss = loss.mean()

                current_loss = loss.item()

                if show_running_loss:
                    print("\rRunning loss: %f" % loss, end="")

                if args.gradient_accumulation_steps > 1:
                    loss = loss / args.gradient_accumulation_steps

                if args.fp16 and scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                tr_loss += loss.item()
                if (step + 1) % args.gradient_accumulation_steps == 0:
                    if args.fp16 and scaler is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                        optimizer.step()

                    scheduler.step()
                    model.zero_grad()
                    global_step += 1

                    if args.logging_steps > 0 and global_step % args.logging_steps == 0:
                        if tb_writer:
                            tb_writer.add_scalar("lr", scheduler.get_last_lr()[0], global_step)
                            tb_writer.add_scalar("loss", (tr_loss - logging_loss) / args.logging_steps, global_step)
                        logging_loss = tr_loss

                    if args.save_steps > 0 and global_step % args.save_steps == 0:
                        output_dir_current = os.path.join(output_dir, "checkpoint-{}".format(global_step))
                        self._save_model(output_dir_current, optimizer, scheduler, model=model)

                if args.max_steps > 0 and global_step > args.max_steps:
                    return global_step, tr_loss / global_step

            # Evaluate at end of epoch
            if args.evaluate_during_training and eval_df is not None:
                results, _, _ = self.eval_model(eval_df, multi_label=multi_label, verbose=verbose, **kwargs)

                logger.info(f" Epoch {current_epoch + 1} - Eval loss: {results.get('eval_loss', 'N/A')}")

                # Update training progress scores
                training_progress_scores["global_step"].append(global_step)
                epoch_steps = max(1, len(train_dataloader))
                epoch_avg_train_loss = (tr_loss - epoch_start_tr_loss) / epoch_steps
                training_progress_scores["train_loss"].append(epoch_avg_train_loss)
                training_progress_scores["eval_loss"].append(results.get('eval_loss', 0))
                for key in results:
                    if key not in ["eval_loss"] and key in training_progress_scores:
                        training_progress_scores[key].append(results[key])
                    elif key not in ["eval_loss"]:
                        if key not in training_progress_scores:
                            training_progress_scores[key] = []
                        training_progress_scores[key].append(results[key])

                # Save training progress
                report = pd.DataFrame(training_progress_scores)
                report.to_csv(os.path.join(output_dir, "training_progress_scores.csv"), index=False)

                # Save checkpoint at end of each epoch
                if args.save_model_every_epoch:
                    output_dir_current = os.path.join(output_dir, "checkpoint-{}-epoch-{}".format(global_step, current_epoch + 1))
                    self._save_model(output_dir_current, optimizer, scheduler, model=model, results=results)
                    logger.info(f" Saved checkpoint to {output_dir_current}")

                # Save best model (defaults to acc if provided, otherwise eval_loss)
                if not best_metric_name:
                    best_metric_name = "acc" if "acc" in results else "eval_loss"
                current_metric = results.get(best_metric_name)
                if current_metric is None:
                    current_metric = results.get("eval_loss", float("inf"))
                    best_metric_name = "eval_loss"
                if best_metric_greater_is_better is None:
                    best_metric_greater_is_better = best_metric_name != "eval_loss"

                is_better = (
                    best_eval_metric is None
                    or (current_metric > best_eval_metric if best_metric_greater_is_better else current_metric < best_eval_metric)
                )
                if is_better:
                    best_eval_metric = current_metric
                    best_model_dir = os.path.join(output_dir, "best_model")
                    self._save_model(best_model_dir, optimizer, scheduler, model=model, results=results)
                    logger.info(f" Updated best model on {best_metric_name}: {best_eval_metric}")
                    early_stopping_counter = 0
                else:
                    early_stopping_counter += 1
                    if hasattr(args, 'use_early_stopping') and args.use_early_stopping:
                        if early_stopping_counter >= args.early_stopping_patience:
                            logger.info(f" Early stopping triggered after {args.early_stopping_patience} epochs")
                            return global_step, tr_loss / global_step
                model.train()
            else:
                # Save checkpoint even without evaluation
                if hasattr(args, 'save_model_every_epoch') and args.save_model_every_epoch:
                    output_dir_current = os.path.join(output_dir, "checkpoint-{}-epoch-{}".format(global_step, current_epoch + 1))
                    self._save_model(output_dir_current, optimizer, scheduler, model=model)
                    logger.info(f" Saved checkpoint to {output_dir_current}")

            if args.max_steps > 0 and global_step > args.max_steps:
                return global_step, tr_loss / global_step

        return global_step, tr_loss / global_step



    def eval_model(self, eval_df, multi_label=False, output_dir=None, verbose=True, silent=False, **kwargs):
        """
        Override: Evaluate with atom index embeddings.

        Returns:
            result: Dictionary with evaluation metrics
            model_outputs: Model predictions
            wrong_predictions: Incorrectly predicted samples
        """
        if output_dir is None:
            output_dir = self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        eval_dataset = self.load_and_cache_examples(eval_df, evaluate=True, multi_label=multi_label)

        result, model_outputs, wrong_predictions = self.evaluate(
            eval_dataset, output_dir, multi_label=multi_label, verbose=verbose, silent=silent, **kwargs
        )

        return result, model_outputs, wrong_predictions

    def evaluate(self, eval_dataset, output_dir, multi_label=False, prefix="", verbose=True, silent=False, **kwargs):
        """
        Override: Evaluate with atom index embeddings.
        """
        model = self.model
        args = self.args

        def collate_with_atom_indices(batch):
            result = {key: [] for key in batch[0].keys()}
            for b in batch:
                for key, value in b.items():
                    result[key].append(value)
            for key in result:
                if isinstance(result[key][0], torch.Tensor):
                    result[key] = torch.stack(result[key])
            return result

        eval_sampler = SequentialSampler(eval_dataset)
        num_workers = min(os.cpu_count() or 1, 12)
        eval_dataloader = DataLoader(
            eval_dataset,
            sampler=eval_sampler,
            batch_size=args.eval_batch_size,
            collate_fn=collate_with_atom_indices,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2 if num_workers > 0 else None,
        )

        if args.n_gpu > 1:
            model = torch.nn.DataParallel(model)

        eval_loss = 0.0
        nb_eval_steps = 0
        preds = None
        out_label_ids = None
        model.eval()
        model.to(self.device)

        for batch in tqdm(eval_dataloader, disable=args.silent or silent, desc="Evaluating"):
            batch = {k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

            with torch.no_grad():
                outputs = model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    labels=batch['labels'],
                    atom_indices=batch['atom_indices'],
                    atom_mask=batch['atom_mask'],
                    distances=batch['distances'],
                    distance_mask=batch['distance_mask'],
                    chirality_atom_indices=batch['chirality_atom_indices'],
                    chirality_types=batch['chirality_types'],
                    chirality_mask=batch['chirality_mask'],
                    bond_atom1_indices=batch['bond_atom1_indices'],
                    bond_atom2_indices=batch['bond_atom2_indices'],
                    bond_types=batch['bond_types'],
                    bond_stereo_types=batch['bond_stereo_types'],
                    bond_mask=batch['bond_mask'],
                )

                tmp_eval_loss = outputs.loss if hasattr(outputs, 'loss') else outputs[0]
                logits = outputs.logits if hasattr(outputs, 'logits') else outputs[1]

                eval_loss += tmp_eval_loss.mean().item()

            nb_eval_steps += 1

            if preds is None:
                preds = logits.detach().cpu().numpy()
                out_label_ids = batch['labels'].detach().cpu().numpy()
            else:
                preds = np.append(preds, logits.detach().cpu().numpy(), axis=0)
                out_label_ids = np.append(out_label_ids, batch['labels'].detach().cpu().numpy(), axis=0)

        eval_loss = eval_loss / nb_eval_steps

        if multi_label:
            preds = (preds > 0.5).astype(int)
        else:
            preds = np.argmax(preds, axis=1)

        results = {"eval_loss": eval_loss}

        # Calculate metrics from kwargs
        for metric_name, metric_func in kwargs.items():
            try:
                results[metric_name] = metric_func(out_label_ids, preds)
            except Exception as e:
                logger.warning(f"Failed to compute metric {metric_name}: {e}")

        # Get wrong predictions
        wrong_predictions = []
        if hasattr(eval_dataset, 'examples') and hasattr(eval_dataset, 'labels'):
            for i, (pred, label) in enumerate(zip(preds, out_label_ids)):
                if pred != label:
                    wrong_predictions.append({
                        'text': eval_dataset.examples[i] if i < len(eval_dataset.examples) else '',
                        'true_label': label,
                        'predicted_label': pred
                    })

        output_eval_file = os.path.join(output_dir, "eval_results.txt")
        with open(output_eval_file, "w") as writer:
            for key in sorted(results.keys()):
                writer.write("{} = {}\n".format(key, str(results[key])))

        return results, preds, wrong_predictions

    def _save_model(self, output_dir, optimizer=None, scheduler=None, model=None, results=None):
        """Save model to output_dir"""
        os.makedirs(output_dir, exist_ok=True)
        if model:
            model_to_save = model.module if hasattr(model, "module") else model
            model_to_save.save_pretrained(output_dir)
            self.tokenizer.save_pretrained(output_dir)
            args_to_save = vars(self.args) if hasattr(self.args, '__dict__') else dict(self.args)
            torch.save(args_to_save, os.path.join(output_dir, "training_args.bin"))
            if optimizer:
                torch.save(optimizer.state_dict(), os.path.join(output_dir, "optimizer.pt"))
            if scheduler:
                torch.save(scheduler.state_dict(), os.path.join(output_dir, "scheduler.pt"))
        if results:
            output_eval_file = os.path.join(output_dir, "eval_results.txt")
            with open(output_eval_file, "w") as writer:
                for key in sorted(results.keys()):
                    writer.write("{} = {}\n".format(key, str(results[key])))


class SmilesClassificationModelWithAtomIndexAndTokenExchange(SmilesClassificationModelWithAtomIndex):
    """
    Classification Model with Atom Index, Distance Support AND Token Exchange Augmentation.

    This model extends SmilesClassificationModelWithAtomIndex to use token exchange

    for order-invariant learning. It swaps reactants and products in reaction SMILES
    and averages the classification loss from both original and augmented inputs.
    """

    def __init__(
        self,
        model_type,
        model_name,
        max_atom_idx=560,
        max_distance=360,
        tokenizer_type=None,
        tokenizer_name=None,
        num_labels=None,
        weight=None,
        args=None,
        use_cuda=True,
        cuda_device=-1,
        freeze_encoder=False,
        freeze_all_but_one=False,
        **kwargs,
    ):
        """
        Initialize the Classification Model with Atom Index, Distance and Token Exchange support.

        Args:
            model_type: Model type ('bert' or 'bert_atom_index')
            model_name: Model name or path
            max_atom_idx: Maximum atom index value (default: 600)
            max_distance: Maximum distance value (default: 400)
            tokenizer_type: Type of tokenizer to use
            tokenizer_name: Name of tokenizer
            num_labels: Number of classification labels
            weight: Optional class weights for loss
            args: Training arguments
            use_cuda: Use GPU if available
            cuda_device: Specific GPU device
            freeze_encoder: Freeze encoder layers
            freeze_all_but_one: Only train last encoder layer
        """
        self.max_atom_idx = max_atom_idx
        self.max_distance = max_distance

        MODEL_CLASSES = {
            "bert_atom_index": (BertConfig, BertForSequenceClassificationWithAtomIndexAndTokenExchange, SmilesTokenizerWithAtomIndex),
            "bert": (BertConfig, BertForSequenceClassificationWithAtomIndexAndTokenExchange, SmilesTokenizerWithAtomIndex),
        }

        if model_type not in MODEL_CLASSES.keys():
            raise NotImplementedError(f"Currently implemented: {MODEL_CLASSES.keys()}")

        self.args = self._load_model_args(model_name)

        if isinstance(args, dict):
            self.args.update_from_dict(args)
        elif isinstance(args, ClassificationArgs):
            self.args = args

        if self.args.thread_count:
            torch.set_num_threads(self.args.thread_count)

        if "sweep_config" in kwargs:
            self.is_sweeping = True
            sweep_config = kwargs.pop("sweep_config")
            sweep_values = sweep_config_to_sweep_values(sweep_config)
            self.args.update_from_dict(sweep_values)
        else:
            self.is_sweeping = False

        if self.args.manual_seed:
            random.seed(self.args.manual_seed)
            np.random.seed(self.args.manual_seed)
            torch.manual_seed(self.args.manual_seed)
            if self.args.n_gpu > 0:
                torch.cuda.manual_seed_all(self.args.manual_seed)

        if self.args.labels_list:
            if num_labels:
                assert num_labels == len(self.args.labels_list)
            if self.args.labels_map:
                try:
                    assert list(self.args.labels_map.keys()) == self.args.labels_list
                except AssertionError:
                    assert [
                        int(key) for key in list(self.args.labels_map.keys())
                    ] == self.args.labels_list
                    self.args.labels_map = {
                        int(key): value for key, value in self.args.labels_map.items()
                    }
            else:
                self.args.labels_map = {
                    label: i for i, label in enumerate(self.args.labels_list)
                }
        else:
            len_labels_list = 2 if not num_labels else num_labels
            self.args.labels_list = [i for i in range(len_labels_list)]

        config_class, model_class, tokenizer_class = MODEL_CLASSES[model_type]

        if tokenizer_type is not None:
            if isinstance(tokenizer_type, str):
                _, _, tokenizer_class = MODEL_CLASSES[tokenizer_type]
            else:
                tokenizer_class = tokenizer_type

        if num_labels:
            self.config = config_class.from_pretrained(
                model_name, num_labels=num_labels, **self.args.config
            )
            self.num_labels = num_labels
        else:
            self.config = config_class.from_pretrained(model_name, **self.args.config)
            self.num_labels = self.config.num_labels
        # Align with SmilesClassificationModelWithAtomIndex defaults.
        if not hasattr(self.config, "use_pooler_for_classification"):
            self.config.use_pooler_for_classification = False

        self.weight = weight

        if use_cuda:
            if torch.cuda.is_available():
                if cuda_device == -1:
                    self.device = torch.device("cuda")
                else:
                    self.device = torch.device(f"cuda:{cuda_device}")
            else:
                raise ValueError("'use_cuda' set to True when cuda is unavailable.")
        else:
            self.device = "cpu"

        # Initialize model with atom index, distance support and token exchange
        if self.weight:
            self.model = model_class.from_pretrained(
                model_name,
                config=self.config,
                max_atom_idx=max_atom_idx,
                max_distance=max_distance,
                weight=torch.Tensor(self.weight).to(self.device),
                **kwargs,
            )
        else:
            self.model = model_class.from_pretrained(
                model_name,
                config=self.config,
                max_atom_idx=max_atom_idx,
                max_distance=max_distance,
                **kwargs
            )

        self.results = {}

        if not use_cuda:
            self.args.fp16 = False

        if self.args.fp16:
            try:
                from torch.cuda import amp
            except AttributeError:
                raise AttributeError("fp16 requires Pytorch >= 1.6.")

        if tokenizer_name is None:
            tokenizer_name = model_name

        self.tokenizer = tokenizer_class.from_pretrained(
            tokenizer_name,
            do_lower_case=self.args.do_lower_case,
            max_atom_idx=max_atom_idx,
            max_distance=max_distance,
            **kwargs
        )

        if self.args.special_tokens_list:
            self.tokenizer.add_tokens(
                self.args.special_tokens_list, special_tokens=True
            )
            self.model.resize_token_embeddings(len(self.tokenizer))

        self.args.model_name = model_name
        self.args.model_type = model_type
        self.args.tokenizer_name = tokenizer_name
        self.args.tokenizer_type = tokenizer_type

        if self.args.wandb_project and not wandb_available:
            warnings.warn("wandb_project specified but wandb is not available.")
            self.args.wandb_project = None

        if freeze_encoder:
            for name, param in self.model.named_parameters():
                if 'classifier' in name:
                    continue
                param.requires_grad = False
        elif freeze_all_but_one:
            n_layers = self.model.config.num_hidden_layers
            for name, param in self.model.named_parameters():
                if str(n_layers-1) in name:
                    continue
                elif 'classifier' in name:
                    continue
                elif 'pooler' in name:
                    continue
                param.requires_grad = False


class SmilesClassificationModelWithAtomIndexAndSupCon(SmilesClassificationModelWithAtomIndex):

    """
    Classification Model with Atom Index, Distance, Token Exchange AND Supervised Contrastive Learning.

    This model combines:
    1. Atom Index embeddings for functional group representation
    2. Token exchange for order-invariant learning
    3. Supervised contrastive loss to cluster same-class reactions

    Loss = 0.8 * classification_loss + 0.2 * contrastive_loss
    """

    def __init__(
        self,
        model_type,
        model_name,
        max_atom_idx=560,
        max_distance=360,
        temperature=0.07,
        cls_loss_weight=0.8,
        con_loss_weight=0.2,
        tokenizer_type=None,
        tokenizer_name=None,
        num_labels=None,
        weight=None,
        args=None,
        use_cuda=True,
        cuda_device=-1,
        freeze_encoder=False,
        freeze_all_but_one=False,
        **kwargs,
    ):
        """
        Initialize the Classification Model with Supervised Contrastive Learning.

        Args:
            model_type: Model type ('bert' or 'bert_atom_index')
            model_name: Model name or path
            max_atom_idx: Maximum atom index value (default: 600)
            max_distance: Maximum distance value (default: 400)
            temperature: Temperature for contrastive loss (default: 0.07)
            cls_loss_weight: Weight for classification loss (default: 0.8)
            con_loss_weight: Weight for contrastive loss (default: 0.2)
            ...
        """
        self.max_atom_idx = max_atom_idx
        self.max_distance = max_distance
        self.temperature = temperature
        self.cls_loss_weight = cls_loss_weight
        self.con_loss_weight = con_loss_weight

        MODEL_CLASSES = {
            "bert_atom_index": (BertConfig, BertForSequenceClassificationWithAtomIndexAndSupCon, SmilesTokenizerWithAtomIndex),
            "bert": (BertConfig, BertForSequenceClassificationWithAtomIndexAndSupCon, SmilesTokenizerWithAtomIndex),
        }

        if model_type not in MODEL_CLASSES.keys():
            raise NotImplementedError(f"Currently implemented: {MODEL_CLASSES.keys()}")

        self.args = self._load_model_args(model_name)

        if isinstance(args, dict):
            self.args.update_from_dict(args)
        elif isinstance(args, ClassificationArgs):
            self.args = args

        if self.args.thread_count:
            torch.set_num_threads(self.args.thread_count)

        if "sweep_config" in kwargs:
            self.is_sweeping = True
            sweep_config = kwargs.pop("sweep_config")
            sweep_values = sweep_config_to_sweep_values(sweep_config)
            self.args.update_from_dict(sweep_values)
        else:
            self.is_sweeping = False

        if self.args.manual_seed:
            random.seed(self.args.manual_seed)
            np.random.seed(self.args.manual_seed)
            torch.manual_seed(self.args.manual_seed)
            if self.args.n_gpu > 0:
                torch.cuda.manual_seed_all(self.args.manual_seed)

        if self.args.labels_list:
            if num_labels:
                assert num_labels == len(self.args.labels_list)
            if self.args.labels_map:
                try:
                    assert list(self.args.labels_map.keys()) == self.args.labels_list
                except AssertionError:
                    assert [
                        int(key) for key in list(self.args.labels_map.keys())
                    ] == self.args.labels_list
                    self.args.labels_map = {
                        int(key): value for key, value in self.args.labels_map.items()
                    }
            else:
                self.args.labels_map = {
                    label: i for i, label in enumerate(self.args.labels_list)
                }
        else:
            len_labels_list = 2 if not num_labels else num_labels
            self.args.labels_list = [i for i in range(len_labels_list)]

        config_class, model_class, tokenizer_class = MODEL_CLASSES[model_type]

        if tokenizer_type is not None:
            if isinstance(tokenizer_type, str):
                _, _, tokenizer_class = MODEL_CLASSES[tokenizer_type]
            else:
                tokenizer_class = tokenizer_type

        if num_labels:
            self.config = config_class.from_pretrained(
                model_name, num_labels=num_labels, **self.args.config
            )
            self.num_labels = num_labels
        else:
            self.config = config_class.from_pretrained(model_name, **self.args.config)
            self.num_labels = self.config.num_labels

        self.weight = weight

        if use_cuda:
            if torch.cuda.is_available():
                if cuda_device == -1:
                    self.device = torch.device("cuda")
                else:
                    self.device = torch.device(f"cuda:{cuda_device}")
            else:
                raise ValueError("'use_cuda' set to True when cuda is unavailable.")
        else:
            self.device = "cpu"

        # Initialize model with atom index, distance, and supervised contrastive learning
        if self.weight:
            self.model = model_class.from_pretrained(
                model_name,
                config=self.config,
                max_atom_idx=max_atom_idx,
                max_distance=max_distance,
                temperature=temperature,
                cls_loss_weight=cls_loss_weight,
                con_loss_weight=con_loss_weight,
                weight=torch.Tensor(self.weight).to(self.device),
                **kwargs,
            )
        else:
            self.model = model_class.from_pretrained(
                model_name,
                config=self.config,
                max_atom_idx=max_atom_idx,
                max_distance=max_distance,
                temperature=temperature,
                cls_loss_weight=cls_loss_weight,
                con_loss_weight=con_loss_weight,
                **kwargs
            )

        self.results = {}

        if not use_cuda:
            self.args.fp16 = False

        if self.args.fp16:
            try:
                from torch.cuda import amp
            except AttributeError:
                raise AttributeError("fp16 requires Pytorch >= 1.6.")

        if tokenizer_name is None:
            tokenizer_name = model_name

        self.tokenizer = tokenizer_class.from_pretrained(
            tokenizer_name,
            do_lower_case=self.args.do_lower_case,
            max_atom_idx=max_atom_idx,
            max_distance=max_distance,
            **kwargs
        )

        if self.args.special_tokens_list:
            self.tokenizer.add_tokens(
                self.args.special_tokens_list, special_tokens=True
            )
            self.model.resize_token_embeddings(len(self.tokenizer))

        self.args.model_name = model_name
        self.args.model_type = model_type
        self.args.tokenizer_name = tokenizer_name
        self.args.tokenizer_type = tokenizer_type

        if self.args.wandb_project and not wandb_available:
            warnings.warn("wandb_project specified but wandb is not available.")
            self.args.wandb_project = None

        if freeze_encoder:
            for name, param in self.model.named_parameters():
                if 'classifier' in name:
                    continue
                param.requires_grad = False
        elif freeze_all_but_one:
            n_layers = self.model.config.num_hidden_layers
            for name, param in self.model.named_parameters():
                if str(n_layers-1) in name:
                    continue
                elif 'classifier' in name:
                    continue
                elif 'pooler' in name:
                    continue
                param.requires_grad = False
