from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class ExtractedPromise(BaseModel):
    owner: str = Field(description="Normalized first name of the accountable person")
    counterparty: Optional[str] = Field(
        default=None,
        description="Recipient first name, 'team', 'client', or null if genuinely unknown",
    )
    action: str = Field(description="Concise verb-object phrase of the deliverable")
    due: Optional[str] = Field(
        default=None,
        description="ISO 8601 timestamp with +05:30 offset, or null if vague/unstated",
    )
    source_span: str = Field(description="Exact verbatim substring from message text")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score 0.0 to 1.0")


class PromiseUpdate(BaseModel):
    target_promise_id: str = Field(description="ID of the open promise being updated (e.g. P001)")
    update_type: Literal["DONE", "CANCELLED", "RESCHEDULED"]
    new_due: Optional[str] = Field(
        default=None,
        description="New ISO 8601 +05:30 timestamp if RESCHEDULED, else null",
    )
    evidence_span: str = Field(
        description="Exact verbatim substring from message text or attachment filename"
    )


class MessageAnalysis(BaseModel):
    promises: List[ExtractedPromise] = Field(default_factory=list)
    updates: List[PromiseUpdate] = Field(default_factory=list)