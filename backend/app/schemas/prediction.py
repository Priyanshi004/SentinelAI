"""
SentinelAI - Prediction Request and Response Schemas
"""

import math
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class PredictionRequest(BaseModel):
    """Incoming network-flow features."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    features: dict[str, float] = Field(
        ...,
        min_length=70,
        max_length=70,
        description="Dictionary containing exactly 70 network-flow features.",
    )

    @field_validator("features")
    @classmethod
    def validate_features(
        cls,
        features: dict[str, float],
    ) -> dict[str, float]:
        """Reject non-finite feature values."""

        if len(features) != 70:
            raise ValueError(
                "Exactly 70 network-flow features are required."
            )

        for name, value in features.items():
            if not math.isfinite(value):
                raise ValueError(
                    f"Feature '{name}' must contain a finite numeric value."
                )

        return features


class PredictionResponse(BaseModel):
    """Machine learning prediction response."""

    prediction: Literal["BENIGN", "ATTACK"]

    prediction_code: Literal[0, 1]

    attack_probability: float = Field(
        ge=0.0,
        le=1.0,
    )

    benign_probability: float = Field(
        ge=0.0,
        le=1.0,
    )

    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )

    model: str