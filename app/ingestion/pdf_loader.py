
import os
import shutil
import pymupdf
import pytesseract

from PIL import Image
from io import BytesIO


# Automatically locate Tesseract on Windows or Linux.
tesseract_path = (
    os.getenv("TESSERACT_CMD")
    or shutil.which("tesseract")
)

# Windows fallback for the existing local installation.
if not tesseract_path and os.name == "nt":
    windows_path = (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )

    if os.path.isfile(windows_path):
        tesseract_path = windows_path

if tesseract_path:
    pytesseract.pytesseract.tesseract_cmd = tesseract_path


def extract_text_with_ocr(page) -> str:
    """
    Extract text from a scanned or image-based PDF page.

    Uses a faster OCR approach:
    1. Render at 300 DPI.
    2. Crop unnecessary white margins.
    3. Enlarge small content regions.
    4. Try the original orientation first.
    5. Try other orientations only when necessary.
    """

    pix = page.get_pixmap(dpi=300, alpha=False)

    image = Image.open(
        BytesIO(pix.tobytes("png"))
    ).convert("RGB")

    # Detect and crop non-white content.
    grayscale = image.convert("L")

    mask = grayscale.point(
        lambda pixel: 255 if pixel < 245 else 0
    )

    bounding_box = mask.getbbox()

    if not bounding_box:
        return ""

    image = image.crop(bounding_box)

    # Enlarge small content regions for better OCR.
    if image.width < 1800:
        scale = min(3, 1800 / image.width)

        image = image.resize(
            (
                int(image.width * scale),
                int(image.height * scale)
            ),
            Image.Resampling.LANCZOS
        )

    def extract_confident_text(data):
        """Extract recognized words and calculate average confidence."""

        words = []
        confidences = []

        for word, confidence in zip(
            data["text"],
            data["conf"]
        ):
            word = word.strip()

            try:
                confidence = float(confidence)
            except (ValueError, TypeError):
                continue

            if word and confidence > 0:
                words.append(word)
                confidences.append(confidence)

        text = " ".join(words)

        average_confidence = (
            sum(confidences) / len(confidences)
            if confidences else 0
        )

        return text, average_confidence

    # First attempt: original orientation.
    data = pytesseract.image_to_data(
        image,
        lang="eng",
        config="--psm 6",
        output_type=pytesseract.Output.DICT
    )

    best_text, best_confidence = extract_confident_text(data)

    # Try other orientations only if initial OCR is unsuccessful.
    if best_confidence < 75 or len(best_text) < 30:

        for angle in (90, 180, 270):

            rotated = image.rotate(
                angle,
                expand=True
            )

            data = pytesseract.image_to_data(
                rotated,
                lang="eng",
                config="--psm 6",
                output_type=pytesseract.Output.DICT
            )

            text, confidence = extract_confident_text(data)

            if confidence > best_confidence:
                best_confidence = confidence
                best_text = text

    return best_text.strip()


def extract_pages(pdf_bytes: bytes) -> list[dict]:
    """
    Extract text from a PDF while preserving page numbers.

    Uses normal PDF text extraction first and OCR as a fallback.
    """

    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")

    pages = []

    try:
        with pymupdf.open(
            stream=pdf_bytes,
            filetype="pdf"
        ) as document:

            if document.is_encrypted:
                raise ValueError(
                    "This PDF is password-protected."
                )

            total_pages = len(document)

            for page_index, page in enumerate(document):

                # First attempt normal PDF text extraction.
                text = page.get_text("text").strip()

                # Use OCR only when normal extraction fails.
                if not text:

                    print(
                        f"OCR processing page "
                        f"{page_index + 1}/{total_pages}..."
                    )

                    text = extract_text_with_ocr(page)

                if text:
                    pages.append({
                        "page_number": page_index + 1,
                        "text": text
                    })

        if not pages:
            raise ValueError(
                "No readable text was found in this PDF."
            )

        return pages

    except ValueError:
        raise

    except Exception as error:
        raise RuntimeError(
            f"Could not process the PDF: {error}"
        ) from error
