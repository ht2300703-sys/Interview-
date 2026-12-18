import os
from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PDFExtractionError(ValueError):
    """Lỗi khi đọc hoặc trích xuất văn bản từ file PDF CV/JD."""


def extract_text_from_pdf(file_path: str | None) -> str:
    """Đọc toàn bộ văn bản từ file PDF (CV hoặc JD) có kiểm tra file lỗi, mã hóa hoặc rỗng."""
    if file_path is None or str(file_path).strip() == "":
        return ""

    path = str(file_path).strip()
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        raise PDFExtractionError("File PDF không tồn tại hoặc rỗng.")

    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            try:
                res = reader.decrypt("")
                if not res:
                    raise PDFExtractionError("File PDF bị mã hóa mật khẩu, không thể đọc.")
            except PDFExtractionError:
                raise
            except Exception as exc:
                raise PDFExtractionError("File PDF bị mã hóa mật khẩu, không thể đọc.") from exc

        pages = [page.extract_text() or "" for page in reader.pages]
    except PDFExtractionError:
        raise
    except (PdfReadError, Exception) as exc:
        raise PDFExtractionError(f"Không thể đọc file PDF (file bị hỏng hoặc sai định dạng): {exc}") from exc

    text = "\n".join(pages).strip()
    if not text:
        raise PDFExtractionError(
            "Không trích xuất được văn bản từ PDF (có thể là PDF ảnh scan hoặc file rỗng)."
        )
    return text
