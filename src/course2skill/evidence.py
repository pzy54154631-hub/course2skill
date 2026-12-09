"""Source attribution and the rationale for a diagnostic decision."""

from pydantic import BaseModel, ConfigDict, Field


class EvidenceRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    source_uri: str = Field(min_length=1)
    note: str = Field(min_length=1)


class DecisionTrace(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    decision: str
    rationale: str
    evidence: list[EvidenceRecord]
