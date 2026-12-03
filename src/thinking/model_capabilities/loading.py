from pathlib import Path
from typing import Self

from transformers import PreTrainedModel, PreTrainedTokenizerBase, AutoModelForCausalLM, AutoTokenizer

from .contracts.loading import LoadingInterface


class Loading(LoadingInterface):
    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase):
        self.model = model
        self.tokenizer = tokenizer

    @classmethod
    def load(
            cls,
            model_referencing: str | Path,
            local_only: bool = True,
            cache: str | Path = None
    ) -> Self:
        tokenizer = AutoTokenizer.from_pretrained(
            model_referencing,
            local_files_only=local_only,
            cache_dir=cache,
        )

        model = AutoModelForCausalLM.from_pretrained(
            model_referencing,
            local_files_only=local_only,
            cache_dir=cache,
        )
        return cls(model, tokenizer)
