from abc import ABC, abstractmethod

from transformers import PreTrainedTokenizerBase, PreTrainedModel

from ...generation_settings import GenerationSettings
from ..._generation import Generation


class ThinkingInterface(ABC):
    """
    Interface for the model usage feature to generate output
    """

    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase

    @abstractmethod
    def create_generation(self, settings: GenerationSettings) -> Generation:
        """
        Creates an output unit before execution

        Args:
            settings: Settings for creating output

        Returns:
            Generation: Object to create the output
        """
        ...
