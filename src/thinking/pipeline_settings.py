"""
This file contains wrappers for the transformers pipeline object.
"""

from dataclasses import dataclass, field, InitVar, asdict
from enum import StrEnum
from typing import Any

import torch
from transformers import pipeline
from transformers import Pipeline as _Pipeline


class Task(StrEnum):
    """
    Collection of valid strings for the pipeline "task" parameter.
    """

    AUDIO_CLASSIFICATION = "audio-classification"
    AUTOMATIC_SPEECH_RECOGNITION = "automatic-speech-recognition"
    TEXT_TO_AUDIO = "text-to-audio"
    FEATURE_EXTRACTION = "feature-extraction"
    TEXT_CLASSIFICATION = "text-classification"
    TOKEN_CLASSIFICATION = "token-classification"
    TABLE_QUESTION_ANSWERING = "table-question-answering"
    DOCUMENT_QUESTION_ANSWERING = "document-question-answering"
    FILL_MASK = "fill-mask"
    TEXT_GENERATION = "text-generation"
    ZERO_SHOT_CLASSIFICATION = "zero-shot-classification"
    ZERO_SHOT_IMAGE_CLASSIFICATION = "zero-shot-image-classification"
    ZERO_SHOT_AUDIO_CLASSIFICATION = "zero-shot-audio-classification"
    IMAGE_CLASSIFICATION = "image-classification"
    IMAGE_FEATURE_EXTRACTION = "image-feature-extraction"
    IMAGE_SEGMENTATION = "image-segmentation"
    IMAGE_TEXT_TO_TEXT = "image-text-to-text"
    OBJECT_DETECTION = "object-detection"
    ZERO_SHOT_OBJECT_DETECTION = "zero-shot-object-detection"
    DECISION = "decision"
    DEPTH_ESTIMATION = "depth-estimation"
    VIDEO_CLASSIFICATION = "video-classification"
    MASK_GENERATION = "mask-generation"
    KEYPOINT_MATCHING = "keypoint-matching"
    ANY_TO_ANY = "any-to-any"


@dataclass
class SourceSettings:
    """
    Collection of pipeline parameters related to the file source.
    """

    model_reference: str
    revision: str | None = None
    use_fast: bool = True
    token: str | bool | None = None
    trust_remote_code: bool | None = False
    local_files_only: bool = True
    cache_dir: str | None = None
    model_kwargs: dict[str, Any] | None = None


@dataclass
class HardwareSettings:
    """
    Collection of pipeline parameters related to the hardware.
    """

    device: int | str | torch.device | None = None
    device_map: str | dict[str, int | str] | None = None
    dtype: str | torch.dtype | None = "auto"


@dataclass
class PipelineSettings:
    """
    The final object that includes all the settings for the pipeline.
    The object includes the hardware settings and the source settings.
    """

    task: Task
    model: InitVar[str]
    pipeline_class: Any | None = None
    kwargs: dict = field(default_factory=dict)

    hardware: HardwareSettings = field(default_factory=HardwareSettings)
    source: SourceSettings = field(init=False)

    def __post_init__(self, model):
        self.source = SourceSettings(model)

    def __call__(self) -> _Pipeline:
        """
        Creates a pipeline object of transformers with the object's parameters.
        """
        return pipeline(**asdict(self))
