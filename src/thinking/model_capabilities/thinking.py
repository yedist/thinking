from .contracts.thinkinginterface import ThinkingInterface

from ..generation_settings import GenerationSettings
from .._generation import Generation


class Thinking(ThinkingInterface):
    def create_generation(self, settings: GenerationSettings) -> Generation:
        return Generation(
            model=self.model,
            tokenizer=self.tokenizer,
            settings=settings
        )
