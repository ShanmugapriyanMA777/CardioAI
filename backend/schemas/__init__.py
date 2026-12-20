"""Pydantic request/response schemas for CardioAI API."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AuthRegisterRequest(BaseModel):
    email: str = Field(..., min_length=4, max_length=255)
    password: str = Field(..., min_length=6, max_length=128)
    full_name: str = Field(default="Researcher", max_length=255)


class AuthLoginRequest(BaseModel):
    email: str
    password: str


class SignalPayload(BaseModel):
    signal: List[List[float]] = Field(..., description="12-lead ECG array as (12, T) or (T, 12)")
    sampling_rate_hz: float = Field(default=100.0, gt=10.0, le=2000.0)
    profile: str = Field(default="diagnostic_standard")
    filename: Optional[str] = None
    source: str = Field(default="api")


class PredictRequest(SignalPayload):
    model_name: str = Field(default="ensemble")
    mc_dropout_samples: int = Field(default=12, ge=1, le=50)
    include_waveforms: bool = Field(default=True)


class ExplainRequest(SignalPayload):
    target_class: Optional[str] = None
    model_name: Optional[str] = None
