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


def extract_text_from_cv(file_path: str | None, filename: str = "") -> str:
    """Đọc văn bản CV đa định dạng: .pdf, .txt, .md, .docx (không cần thư viện ngoài cho .docx/.txt/.md)."""
    if file_path is None or str(file_path).strip() == "":
        return ""

    path = str(file_path).strip()
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        raise PDFExtractionError("File CV không tồn tại hoặc rỗng.")

    ext = os.path.splitext(filename or path)[1].lower()
    if ext in (".txt", ".md", ".markdown"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read().strip()
        except UnicodeDecodeError:
            with open(path, "r", encoding="latin-1", errors="ignore") as f:
                text = f.read().strip()
        if not text:
            raise PDFExtractionError("File CV văn bản (.txt/.md) đang rỗng.")
        return text

    if ext == ".docx":
        import zipfile
        import xml.etree.ElementTree as ET
        try:
            with zipfile.ZipFile(path) as zf:
                xml_bytes = zf.read("word/document.xml")
            root = ET.fromstring(xml_bytes)
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            paras = []
            for p in root.findall(".//w:p", ns):
                t = "".join(el.text or "" for el in p.findall(".//w:t", ns)).strip()
                if t:
                    paras.append(t)
            text = "\n".join(paras).strip()
        except Exception as exc:
            raise PDFExtractionError(f"Không thể đọc file DOCX: {exc}") from exc
        if not text:
            raise PDFExtractionError("File CV DOCX không có nội dung văn bản.")
        return text

    return extract_text_from_pdf(path)
