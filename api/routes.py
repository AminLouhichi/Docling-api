from fastapi import APIRouter, UploadFile, File, HTTPException, status
from fastapi.responses import JSONResponse
from typing import List

from app.models.schemas import ExtractionResult, HealthResponse, DocumentMetadata
from app.services.document_processor import DocumentProcessor
from datetime import datetime


router = APIRouter()

ALLOWED_TYPES = {
    "application/pdf",
    "image/png",
    "image/jpeg",
    "image/tiff",
    "image/bmp",
}

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".bmp"}


def validate_file(file: UploadFile) -> None:
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file type. Allowed types: {', '.join(ALLOWED_TYPES)}",
        )
    
    extension = None
    if "." in file.filename:
        extension = "." + file.filename.rsplit(".", 1)[1].lower()
    
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file extension. Allowed extensions: {', '.join(ALLOWED_EXTENSIONS)}",
        )


processor = DocumentProcessor()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy",
        version="0.1.0",
        timestamp=datetime.now(),
        models_loaded=processor.pdf_converter is not None,
    )


@router.post("/extract", response_model=ExtractionResult)
async def extract_document(file: UploadFile = File(...)):
    validate_file(file)
    
    try:
        content = await file.read()
        
        if len(content) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Empty file provided",
            )
        
        max_size = 50 * 1024 * 1024
        if len(content) > max_size:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File too large. Maximum size: {max_size / (1024*1024)}MB",
            )
        
        result = await processor.process_document(
            content=content,
            filename=file.filename,
            content_type=file.content_type,
        )
        
        if not result.success:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=result.error,
            )
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Processing failed: {str(e)}",
        )


@router.post("/extract/batch", response_model=List[ExtractionResult])
async def extract_documents_batch(files: List[UploadFile] = File(...)):
    if len(files) > 10:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Maximum 10 files allowed per batch",
        )
    
    results = []
    
    for file in files:
        try:
            validate_file(file)
            content = await file.read()
            
            if len(content) == 0:
                results.append(ExtractionResult(
                    success=False,
                    text="",
                    metadata=DocumentMetadata(
                        filename=file.filename,
                        content_type=file.content_type,
                        file_size=0,
                    ),
                    error="Empty file provided",
                ))
                continue
            
            result = await processor.process_document(
                content=content,
                filename=file.filename,
                content_type=file.content_type,
            )
            results.append(result)
            
        except HTTPException as e:
            results.append(ExtractionResult(
                success=False,
                text="",
                metadata=DocumentMetadata(
                    filename=file.filename,
                    content_type=file.content_type,
                    file_size=0,
                ),
                error=str(e.detail),
            ))
        except Exception as e:
            results.append(ExtractionResult(
                success=False,
                text="",
                metadata=DocumentMetadata(
                    filename=file.filename,
                    content_type=file.content_type,
                    file_size=0,
                ),
                error=str(e),
            ))
    
    return results
