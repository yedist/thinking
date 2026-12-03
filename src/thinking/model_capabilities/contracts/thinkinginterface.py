from abc import ABC, abstractmethod

from transformers import PreTrainedTokenizerBase, PreTrainedModel

from ...generation_settings import GenerationSettings
from ..._generation import Generation


class ThinkingInterface(ABC):
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase

    @abstractmethod
    def create_generation(self, settings: GenerationSettings) -> Generation:
        ...
