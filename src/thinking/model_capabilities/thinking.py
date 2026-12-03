from .contracts.thinking import ThinkingInterface

from ..generation_settings import GenerationSettings
from .._generation import Generation


class Thinking(ThinkingInterface):
    """
    A feature that enables the model to generate executable output units
    """

    def create_generation(self, settings: GenerationSettings) -> Generation:
        """
        Creates an object for generating the output, using the model.
        The architecture separates the model object—intended to serve as a (logically) immutable foundation,
        for output generation—from the output management object specific to each request,
        which may vary from one request to another.

        Args:
            settings: Settings for creating output.

        Returns:
            Generation: Object to create the output
        """
        return Generation(
            model=self.model,
            tokenizer=self.tokenizer,
            settings=settings
        )
