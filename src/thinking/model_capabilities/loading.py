from pathlib import Path
from typing import Self

from transformers import PreTrainedModel, PreTrainedTokenizerBase, AutoModelForCausalLM, AutoTokenizer

from .contracts.loading import LoadingInterface


class Loading(LoadingInterface):
    """
    A feature that allows a model to load its own components from
    a local or remote repository
    """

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
        """
        Loads—and potentially downloads—the model components, then uses them to initialize itself.
        Loading can be restricted to local sources only.

        Arguments:
            model_referencing:
                A local path to the model, or the repository ID of the
                model on the Hugging Face Hub.

            local_only:
                When this parameter is disabled, missing files can be downloaded from
                the Hugging Face Hub.

            cache:
                A path to the directory where model files are stored.
                The default value is determined by the `huggingface_hub` library.

        Return value:
            Model: The model object after loading.
        """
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
