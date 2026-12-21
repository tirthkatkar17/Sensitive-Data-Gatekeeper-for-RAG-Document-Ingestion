"""Policy YAML loader and validation helpers."""

from __future__ import annotations

from pathlib import Path
import yaml
from pydantic import BaseModel, Field, model_validator

from gatekeeper.models import ClearanceLevel, PolicyAction


class ThresholdsConfig(BaseModel):
    high_confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    medium_confidence: float = Field(default=0.55, ge=0.0, le=1.0)


class ChunkingConfig(BaseModel):
    chunk_size_chars: int = Field(default=800, gt=0)
    chunk_overlap_chars: int = Field(default=150, ge=0)

    @model_validator(mode="after")
    def validate_overlap(self) -> ChunkingConfig:
        if self.chunk_overlap_chars >= self.chunk_size_chars:
            raise ValueError("chunk_overlap_chars must be smaller than chunk_size_chars")
        return self


class CategoryPolicy(BaseModel):
    description: str = ""
    action_high: PolicyAction = PolicyAction.REDACT
    action_medium: PolicyAction = PolicyAction.QUARANTINE
    action_low: PolicyAction = PolicyAction.ALLOW
    placeholder: str = "[REDACTED]"
    min_clearance: ClearanceLevel = ClearanceLevel.INTERNAL


class PolicyConfig(BaseModel):
    version: str = "1.0"
    default_action: PolicyAction = PolicyAction.ALLOW
    thresholds: ThresholdsConfig = Field(default_factory=ThresholdsConfig)
    clearance_levels: list[ClearanceLevel] = Field(
        default_factory=lambda: [
            ClearanceLevel.PUBLIC,
            ClearanceLevel.INTERNAL,
            ClearanceLevel.CONFIDENTIAL,
            ClearanceLevel.RESTRICTED,
        ]
    )
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    categories: dict[str, CategoryPolicy] = Field(default_factory=dict)

    def action_for(self, category: str, confidence: float) -> PolicyAction:
        rule = self.categories.get(category)
        if rule is None:
            return self.default_action
        if confidence >= self.thresholds.high_confidence:
            return rule.action_high
        if confidence >= self.thresholds.medium_confidence:
            return rule.action_medium
        return rule.action_low

    def placeholder_for(self, category: str) -> str:
        rule = self.categories.get(category)
        return rule.placeholder if rule else f"[REDACTED:{category}]"

    def min_clearance_for(self, category: str) -> ClearanceLevel:
        rule = self.categories.get(category)
        return rule.min_clearance if rule else ClearanceLevel.INTERNAL

    def max_clearance(self, a: ClearanceLevel, b: ClearanceLevel) -> ClearanceLevel:
        order = {lvl: idx for idx, lvl in enumerate(self.clearance_levels)}
        return a if order.get(a, 0) >= order.get(b, 0) else b


def load_policy(path: str | Path | None = None) -> PolicyConfig:
    """Load and validate policy YAML from disk."""
    if path is None:
        path = Path(__file__).resolve().parents[2] / "config" / "policy.yaml"
    policy_path = Path(path)
    with policy_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return PolicyConfig.model_validate(raw)
