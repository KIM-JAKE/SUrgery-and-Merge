import os
from typing import List

import numpy as np
from torch.utils.data import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from transformers.tokenization_utils_base import BatchEncoding

from _datasets import register_dataset
from _datasets._utils import BaseDataset
from utils.global_consts import DATASET_PATH


class MyCLINC150(Dataset):
    """
    Thin wrapper around the Hugging Face DeepPavlov/clinc150 dataset that performs
    tokenisation up-front so BaseDataset can partition it across clients.
    """

    HF_DATASET_ID = "DeepPavlov/clinc150"

    def __init__(
        self,
        root: str,
        split: str,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 64,
        download: bool = True,
    ) -> None:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "The `datasets` library is required for CLINC-150. "
                "Install it with `pip install datasets`."
            ) from exc

        self.root = root
        self.split = split
        self.tokenizer = tokenizer
        self.max_length = max_length

        cache_dir = os.path.join(self.root, "clinc150", "hf_cache")
        os.makedirs(cache_dir, exist_ok=True)

        try:
            dataset = load_dataset(
                self.HF_DATASET_ID,
                split=split,
                cache_dir=cache_dir,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load split '{split}' from {self.HF_DATASET_ID}. "
                "Ensure network access is available the first time you use this dataset."
            ) from exc

        texts = self._extract_texts(dataset)
        labels = self._extract_labels(dataset)

        self.data = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        self.targets = np.asarray(labels, dtype=np.int64)

    @staticmethod
    def _extract_texts(dataset) -> List[str]:
        column_names = set(dataset.column_names)
        if "utterance" in column_names:
            texts = dataset["utterance"]
            return [MyCLINC150._sanitize_text(text) for text in texts]
        if "text" in column_names:
            texts = dataset["text"]
            return [MyCLINC150._sanitize_text(text) for text in texts]
        raise KeyError(f"Could not find a text column in CLINC150. Columns: {dataset.column_names}")

    @staticmethod
    def _extract_labels(dataset) -> List[int]:
        column_names = set(dataset.column_names)
        if "label" in column_names:
            labels = dataset["label"]
            if len(labels) == 0:
                return []
            non_null_labels = [label for label in labels if label is not None]
            if non_null_labels and isinstance(non_null_labels[0], str):
                unique_labels = sorted(set(non_null_labels))
                mapping = {label: idx for idx, label in enumerate(unique_labels)}
                none_index = len(mapping)
                return [mapping[label] if label is not None else none_index for label in labels]
            numeric_labels = [int(label) for label in non_null_labels] if non_null_labels else []
            none_index = (max(numeric_labels) + 1) if numeric_labels else 0
            return [int(label) if label is not None else none_index for label in labels]

        if "intent" in column_names:
            intents = dataset["intent"]
            if len(intents) == 0:
                return []
            non_null_intents = [intent for intent in intents if intent is not None]
            unique_labels = sorted(set(non_null_intents))
            mapping = {label: idx for idx, label in enumerate(unique_labels)}
            none_index = len(mapping)
            return [mapping[label] if label is not None else none_index for label in intents]

        raise KeyError(f"Could not find a label column in CLINC150. Columns: {dataset.column_names}")

    @staticmethod
    def _sanitize_text(text) -> str:
        if text is None:
            return ""
        if isinstance(text, str):
            return text
        if isinstance(text, (list, tuple)):
            return " ".join(str(token) for token in text if token is not None)
        return str(text)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        encoded = {key: value[index] for key, value in self.data.items()}
        return BatchEncoding(encoded), self.targets[index]


@register_dataset("seq-clinc150")
class SequentialCLINC150(BaseDataset):
    N_CLASSES_PER_TASK = 15
    N_TASKS = 10
    IS_TEXT = True

    INPUT_SHAPE = 64

    def __init__(
        self,
        num_clients: int,
        batch_size: int,
        train_transform: str = None,
        test_transform: str = None,
        partition_mode: str = "distribution",
        distribution_alpha: float = 0.5,
        class_quantity: int = 1,
        tokenizer_name: str = "t5-small",
        max_length: int = 64,
    ):
        super().__init__(num_clients, batch_size, partition_mode, distribution_alpha, class_quantity)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length

        for split in ["train", "test"]:
            dataset = MyCLINC150(
                DATASET_PATH,
                split="train" if split == "train" else "test",
                tokenizer=self.tokenizer,
                max_length=self.max_length,
                download=True,
            )
            setattr(self, f"{split}_dataset", dataset)

        self._split_fcil_OOS(num_clients, partition_mode, distribution_alpha, class_quantity)

        for split in ["train", "test"]:
            getattr(self, f"{split}_dataset").data = None
            getattr(self, f"{split}_dataset").targets = None

    def train_transform(self, x):
        return x

    def test_transform(self, x):
        return x


@register_dataset("joint-clinc150")
class JointCLINC150(SequentialCLINC150):
    N_CLASSES_PER_TASK = 150
    N_TASKS = 1
