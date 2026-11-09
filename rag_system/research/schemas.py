"""Structured outputs each research agent must return; validated before use."""
from typing import List, Literal

from pydantic import BaseModel, Field, field_validator


def _clean(text, limit):
    return " ".join(str(text).split())[:limit]


MAX_QUERY_WORDS = 20


class ResearchPlan(BaseModel):
    """Planner output: short search queries; long keyword lists score below the relevance cutoff."""
    sub_questions: List[str] = Field(min_length=1)

    @field_validator("sub_questions")
    @classmethod
    def distinct_short_nonblank(cls, values):
        cleaned = list(dict.fromkeys(_clean(v, 300) for v in values if str(v).strip()))
        if not cleaned:
            raise ValueError("At least one non-blank sub-question is required.")
        if any(len(v.split()) > MAX_QUERY_WORDS for v in cleaned):
            raise ValueError(f"Each search query must be at most {MAX_QUERY_WORDS} words.")
        return cleaned


class PaperAnalysis(BaseModel):
    source_ids: List[int] = Field(min_length=1)
    title: str
    problem: str
    method: str
    evaluation: str = ""
    findings: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)


class AnalysisResult(BaseModel):
    papers: List[PaperAnalysis] = Field(min_length=1)


class ComparisonPoint(BaseModel):
    dimension: str
    summary: str
    source_ids: List[int] = Field(min_length=1)


class ComparisonResult(BaseModel):
    points: List[ComparisonPoint] = Field(default_factory=list)


class ResearchGap(BaseModel):
    gap: str
    evidence: str
    source_ids: List[int] = Field(min_length=1)
    suggested_direction: str


class GapResult(BaseModel):
    gaps: List[ResearchGap] = Field(default_factory=list)


class ClaimCheck(BaseModel):
    claim: str
    source_ids: List[int] = Field(default_factory=list)
    supported: Literal["yes", "partly", "no"]
    note: str = ""


class VerificationResult(BaseModel):
    claims: List[ClaimCheck] = Field(default_factory=list)
