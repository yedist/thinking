from abc import ABC, abstractmethod
from pathlib import Path
from typing import Self

from transformers import PreTrainedTokenizerBase, PreTrainedModel


class LoadingInterface(ABC):
    @abstractmethod
    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase):
        ...

    @classmethod
    @abstractmethod
    def load(
            cls,
            model_referencing: str | Path,
            local_only: bool = True,
            cache: str | Path = None
    ) -> Self:
        ...
