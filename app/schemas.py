from typing import Optional
from pydantic import BaseModel


class ChatRequest(BaseModel):
    question: str
    top_k: int = 5


class IngestUrlRequest(BaseModel):
    url: str
    name: Optional[str] = None


class IngestResponse(BaseModel):
    message: str
    source_id: int


class SourceDocument(BaseModel):
    id: int
    url: str
    name: str
    status: str
    chunk_count: int
    error_message: Optional[str] = None
    ingested_at: str


class ChatConfig(BaseModel):
    provider: str
    model: str
