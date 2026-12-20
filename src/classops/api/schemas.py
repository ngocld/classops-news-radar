"""Request / response schemas (rendered in Swagger at /docs)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from classops.config import LABELS

Channel = Literal["World", "Sports", "Business", "Sci/Tech"]
Decision = Literal["auto", "flag", "review", "ood"]


class NewsItem(BaseModel):
    text: str = Field(..., min_length=10, max_length=5000, description="Summary / body of the news item")
    title: str | None = Field(None, max_length=300, description="Optional headline, prepended to the text")
    source: str | None = Field(None, max_length=120, description="Feed name, e.g. 'Reuters RSS'")

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be blank")
        return v

    model_config = {"json_schema_extra": {"examples": [{
        "title": "US weighs new tariffs on Southeast Asian electronics imports",
        "text": "Washington is considering tariffs of up to 25% on electronic components assembled in "
                "Vietnam and Thailand, officials said on Monday.",
        "source": "Reuters RSS"}]}}


class BatchRequest(BaseModel):
    items: list[NewsItem] = Field(..., min_length=1, max_length=1000)


class Explanation(BaseModel):
    lime: dict
    linear: dict
    neighbours: list[dict]


class Prediction(BaseModel):
    id: str = Field(..., description="Prediction id – use it for /feedback")
    channel: Channel
    probabilities: dict[str, float]
    confidence: float
    entropy: float
    decision: Decision = Field(..., description="auto = routed; flag = routed + 'uncertain'; review = human queue; "
                                                "ood = out of scope, not routed")
    is_ood: bool
    ood_score: float
    secondary_channel: Channel | None = Field(None, description="Also routed here when the item is ambiguous")
    departments: list[str]
    level2: str | None = Field(None, description="Sci/Tech sub-topic (hierarchical level 2)")
    model_version: str
    latency_ms: float
    cached: bool = False
    explanation: Explanation | None = None


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    summary: dict[str, int]


class FeedbackRequest(BaseModel):
    prediction_id: str
    kind: Literal["confirm", "correct", "irrelevant"] = Field(
        ..., description="confirm = right channel; correct = wrong channel (give label); irrelevant = not for me")
    label: str | None = Field(None, description=f"Correct channel: one of {LABELS} or 'OOD'")
    user_id: str | None = Field(None, description="Pseudonymised before storage")

    @field_validator("label")
    @classmethod
    def valid_label(cls, v: str | None) -> str | None:
        if v is not None and v not in [*LABELS, "OOD"]:
            raise ValueError(f"label must be one of {LABELS + ['OOD']}")
        return v


class LabelRequest(BaseModel):
    label: str = Field(..., description=f"One of {LABELS} or 'OOD'")
    reviewer: str | None = None

    @field_validator("label")
    @classmethod
    def valid_label(cls, v: str) -> str:
        if v not in [*LABELS, "OOD"]:
            raise ValueError(f"label must be one of {LABELS + ['OOD']}")
        return v


class ExplainRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=5000)
    title: str | None = None
