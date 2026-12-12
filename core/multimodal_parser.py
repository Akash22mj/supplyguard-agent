import os
import mimetypes
from google.genai import types
from core.llm_router import DualModelRouter


class MultimodalDocumentParser:
    """
    Ed Donner Core Track Week 2-3 Multimodal Ingestion:
    Uses Gemini Vision / Multimodal document understanding to extract structured
    line items, HSN/SAC codes, GST slabs, and legal clauses from uploaded
    PDFs, invoice photos (PNG/JPG/WEBP), or plain text files.
    """

    def __init__(self) -> None:
        self.router = DualModelRouter()

    def extract_text_from_file(self, file_path: str) -> tuple[str, str]:
        if not file_path or not os.path.exists(file_path):
            return "", "No file provided"

        ext = os.path.splitext(file_path)[1].lower()
        if ext in (".txt", ".md", ".csv", ".json"):
            with open(file_path, "r", encoding="utf-8", errors="ignore") as fh:
                return fh.read().strip(), f"Plaintext File ({ext})"

        mime_type, _ = mimetypes.guess_type(file_path)
        if not mime_type:
            mime_type = "application/pdf" if ext == ".pdf" else "image/png"

        with open(file_path, "rb") as fh:
            raw_bytes = fh.read()

        prompt = (
            "Extract ALL text, vendor metadata, invoice/PO numbers, line item tables "
            "(description, HSN/SAC code, quantity, unit price, GST rate, line total), "
            "and fine-print contract/payment clauses verbatim from this supplier document. "
            "Preserve exact numbers and currency values."
        )

        last_err = None
        for _ in range(max(1, len(self.router.gemini_keys))):
            try:
                client = self.router._next_gemini_client()
                resp = client.models.generate_content(
                    model=self.router.gemini_model,
                    contents=[
                        types.Part.from_bytes(data=raw_bytes, mime_type=mime_type),
                        prompt,
                    ],
                )
                return (resp.text or "").strip(), f"Gemini Multimodal Vision OCR ({mime_type})"
            except Exception as exc:
                last_err = exc

        raise RuntimeError(f"Multimodal document extraction failed: {last_err}")