from abc import ABC, abstractmethod
from pathlib import Path
from typing import Self

from transformers import PreTrainedTokenizerBase, PreTrainedModel


class LoadingInterface(ABC):
    """
    Model Component Loading Feature Interface
    """

    @abstractmethod
    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase):
        ...

    @classmethod
    @abstractmethod
    def load(cls, model_referencing: str | Path) -> Self:
        """
        Loads the model components and initializes itself using them.
        """
        ...
