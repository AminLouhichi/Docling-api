from typing import Optional, List
import time
import io
import tempfile
from pathlib import Path

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend

from PIL import Image

from app.models.schemas import ExtractionResult, DocumentMetadata, TextBlock


class DocumentProcessor:
    def __init__(self):
        self.pdf_converter = None
        self.granite_processor = None
        self.granite_model = None
        self._initialize_processors()

    def _initialize_processors(self):
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = True

        self.pdf_converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options,
                    backend=PyPdfiumDocumentBackend,
                )
            }
        )

    def _initialize_granite(self):
        if self.granite_model is None:
            from transformers import AutoProcessor, AutoModelForImageTextToText
            import torch
            
            self.granite_processor = AutoProcessor.from_pretrained(
                "ibm-granite/granite-vision-3.3-2b",
                trust_remote_code=True,
            )
            self.granite_model = AutoModelForImageTextToText.from_pretrained(
                "ibm-granite/granite-vision-3.3-2b",
                trust_remote_code=True,
                torch_dtype=torch.float16,
                device_map="auto",
            )
            self.granite_model.eval()

    async def process_pdf(
        self,
        content: bytes,
        filename: str,
        content_type: str,
    ) -> ExtractionResult:
        start_time = time.time()
        
        try:
            import uuid
            temp_dir = tempfile.gettempdir()
            temp_filename = f"docling_{uuid.uuid4()}.pdf"
            tmp_path = Path(temp_dir) / temp_filename
            
            with open(tmp_path, "wb") as f:
                f.write(content)
            
            try:
                result = self.pdf_converter.convert(tmp_path)
            finally:
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass
            
            text_parts = []
            structured_blocks = []
            
            doc = result.document
            
            full_text = doc.export_to_text()
            
            if hasattr(doc, 'pages') and doc.pages:
                for page in doc.pages.values():
                    page_num = page.page_no
                    page_text = page.export_to_text() if hasattr(page, 'export_to_text') else ""
                    if page_text:
                        text_parts.append(page_text)
                    
                    structured_blocks.append(
                        TextBlock(
                            text=page_text,
                            page=page_num,
                        )
                    )
            
            if not full_text:
                full_text = "\n\n".join(text_parts)
            
            page_count = doc.num_pages() if callable(getattr(doc, 'num_pages', None)) else len(doc.pages) if hasattr(doc, 'pages') else None
            
            processing_time = (time.time() - start_time) * 1000
            
            metadata = DocumentMetadata(
                filename=filename,
                content_type=content_type,
                file_size=len(content),
                page_count=page_count,
                language="fr",
                processing_time_ms=processing_time,
            )
            
            return ExtractionResult(
                success=True,
                text=full_text,
                structured_text=structured_blocks,
                metadata=metadata,
            )
            
        except Exception as e:
            processing_time = (time.time() - start_time) * 1000
            metadata = DocumentMetadata(
                filename=filename,
                content_type=content_type,
                file_size=len(content),
                language="fr",
                processing_time_ms=processing_time,
            )
            return ExtractionResult(
                success=False,
                text="",
                metadata=metadata,
                error=str(e),
            )

    async def process_image(
        self,
        content: bytes,
        filename: str,
        content_type: str,
    ) -> ExtractionResult:
        start_time = time.time()
        
        try:
            image = Image.open(io.BytesIO(content))
            
            if image.mode not in ("RGB", "L"):
                image = image.convert("RGB")
            
            self._initialize_granite()
            
            from transformers import AutoProcessor
            import torch
            
            prompt = "Extract all text from this image. Return only the extracted text without any additional description."
            
            inputs = self.granite_processor(
                text=prompt,
                images=image,
                return_tensors="pt",
            ).to(torch.float16)
            
            with torch.no_grad():
                generated_ids = self.granite_model.generate(
                    **inputs,
                    max_new_tokens=4096,
                    num_beams=3,
                )
            
            generated_text = self.granite_processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
            )[0]
            
            full_text = generated_text
            
            structured_blocks = [
                TextBlock(
                    text=full_text,
                    page=1,
                )
            ]
            
            processing_time = (time.time() - start_time) * 1000
            
            metadata = DocumentMetadata(
                filename=filename,
                content_type=content_type,
                file_size=len(content),
                page_count=1,
                language="fr",
                processing_time_ms=processing_time,
            )
            
            return ExtractionResult(
                success=True,
                text=full_text,
                structured_text=structured_blocks,
                metadata=metadata,
            )
            
        except Exception as e:
            processing_time = (time.time() - start_time) * 1000
            metadata = DocumentMetadata(
                filename=filename,
                content_type=content_type,
                file_size=len(content),
                language="fr",
                processing_time_ms=processing_time,
            )
            return ExtractionResult(
                success=False,
                text="",
                metadata=metadata,
                error=str(e),
            )

    async def process_document(
        self,
        content: bytes,
        filename: str,
        content_type: str,
    ) -> ExtractionResult:
        if content_type == "application/pdf" or filename.lower().endswith(".pdf"):
            return await self.process_pdf(content, filename, content_type)
        elif content_type.startswith("image/") or filename.lower().endswith((".png", ".jpg", ".jpeg", ".tiff", ".bmp")):
            return await self.process_image(content, filename, content_type)
        else:
            metadata = DocumentMetadata(
                filename=filename,
                content_type=content_type,
                file_size=len(content),
            )
            return ExtractionResult(
                success=False,
                text="",
                metadata=metadata,
                error=f"Unsupported file type: {content_type}",
            )
