from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime


class DocumentMetadata(BaseModel):
    filename: str
    content_type: str
    file_size: int
    page_count: Optional[int] = None
    language: Optional[str] = None
    processing_time_ms: Optional[float] = None


class TextBlock(BaseModel):
    text: str
    page: Optional[int] = None
    bbox: Optional[List[float]] = None
    confidence: Optional[float] = None


class ExtractionResult(BaseModel):
    success: bool
    text: str
    structured_text: Optional[List[TextBlock]] = None
    metadata: DocumentMetadata
    error: Optional[str] = None
    warnings: Optional[List[str]] = None


class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: datetime
    models_loaded: bool
