"""Document- and ingestion-related schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

TrustLevelValue = Literal["verified", "unverified"]


class DocumentOut(BaseModel):
    id: str
    title: str
    text: str
    metadata: dict[str, str] = Field(default_factory=dict)
    trust_level: TrustLevelValue = Field(
        default="unverified",
        description=(
            "Server-owned trust level. 'verified' is set only by an operator through "
            "PUT /documents/{id}/trust and resets to 'unverified' when the document's text changes."
        ),
    )
    content_sha256: str = Field(
        default="",
        description=(
            "SHA-256 of the stored document text, which marking the document verified takes. Where the document view "
            "masks personal data, ``text`` is the masked text, and a key that may not verify documents gets an empty hash if anything in it is masked."
        ),
    )
    citation_version: str = Field(
        default="",
        description="The version of the text that citation links name. It changes with the text and says nothing about it.",
    )
    chunk_count: int | None = Field(default=None, description="Passages in the index. Null when it holds none of this document.")


class DocumentTrustUpdate(BaseModel):
    trust_level: TrustLevelValue
    content_sha256: str | None = Field(
        default=None,
        description=(
            "SHA-256 of the document text the operator reviewed. Required when marking a document "
            "'verified'; if the stored text differs, the request fails with 409. Optional when "
            "marking a document 'unverified'."
        ),
    )


class DocumentTrustOut(BaseModel):
    document_id: str
    title: str
    trust_level: TrustLevelValue
    content_sha256: str = Field(description="SHA-256 of the stored text the decision is bound to.")


class IngestTextRequest(BaseModel):
    title: str
    text: str
    metadata: dict[str, str] | None = None
    sync: bool = False
    ocr_policy: str | None = None
    langextract_profile_override: str | None = None
    langextract_prompt_override: str | None = None


class IngestResponse(BaseModel):
    document_id: str
    title: str
    chunk_count: int


class UploadStatus(BaseModel):
    """A file that is read in the background. The document exists once the status is "stored"."""

    upload_id: str
    title: str
    status: Literal["reading", "stored", "failed"]
    document_id: str | None = None
    chunk_count: int | None = None
    error: str | None = None


class ParsedBlock(BaseModel):
    type: str
    text: str = ""
    page: int | None = None
    heading_level: int | None = None
    confidence: float = 1.0
    metadata: dict[str, object] = Field(default_factory=dict)


class ParsedPage(BaseModel):
    number: int
    text: str = ""
    confidence: float = 1.0
    metadata: dict[str, object] = Field(default_factory=dict)
    blocks: list[ParsedBlock] = Field(default_factory=list)


class DocumentPreviewResponse(BaseModel):
    document_id: str
    title: str
    parser_provider: str
    parser_engine: str
    confidence: float = 0.0
    used_ocr: bool = False
    page_count: int = 0
    block_count: int = 0
    warnings: list[str] = Field(default_factory=list)
    blocks: list[ParsedBlock] = Field(default_factory=list)
    pages: list[ParsedPage] = Field(default_factory=list)


class DocumentSpanResponse(BaseModel):
    document_id: str
    title: str
    start_char: int
    end_char: int
    window_start: int
    window_end: int
    before: str
    text: str
    after: str
    total_length: int
    trust_level: TrustLevelValue
    pii_redacted: bool = False
