
from pathlib import Path

import pymupdf

from langchain_core.documents import Document

from langchain_community.document_loaders import (
    Docx2txtLoader,
    TextLoader,
    UnstructuredPowerPointLoader,
    CSVLoader,
    UnstructuredExcelLoader
)

from backend.vision.vision_provider import extract_text_from_image


MIN_TEXT_CHARACTERS = 100
MIN_IMAGE_COVERAGE = 0.20


def should_use_vision(page, extracted_text):
    images = page.get_image_info()

    if len(extracted_text) < MIN_TEXT_CHARACTERS:
        return True

    page_area = page.rect.width * page.rect.height

    for image in images:
        bbox = image.get("bbox")

        if not bbox:
            continue

        image_area = (
            (bbox[2] - bbox[0])
            * (bbox[3] - bbox[1])
        )

        if image_area / page_area >= MIN_IMAGE_COVERAGE:
            return True

    return False


def load_pdf_with_vision(file_path, stats=None):
    documents = []

    if stats is None:
        stats = {
            "total_pages": 0,
            "text_only_pages": 0,
            "vision_triggered": 0,
            "vision_success": 0,
            "vision_failed": 0
        }

    pdf = pymupdf.open(file_path)
    stats["total_pages"] += len(pdf)

    try:
        for page_number, page in enumerate(pdf):

            extracted_text = page.get_text("text").strip()

            if should_use_vision(page, extracted_text):

                stats["vision_triggered"] += 1

                print(
                    f"Page {page_number + 1}: "
                    "Vision extraction triggered."
                )

                pixmap = page.get_pixmap(
                    matrix=pymupdf.Matrix(2, 2),
                    alpha=False
                )

                image_bytes = pixmap.tobytes("png")

                try:
                    vision_text = extract_text_from_image(
                        image_bytes,
                        mime_type="image/png"
                    )

                    if not vision_text or not vision_text.strip():
                        raise ValueError(
                            "Vision returned empty text."
                        )

                    extracted_text = vision_text.strip()
                    stats["vision_success"] += 1

                    print(
                        f"Page {page_number + 1}: "
                        "Vision extraction successful."
                    )

                except Exception as error:
                    stats["vision_failed"] += 1

                    print(
                        f"Page {page_number + 1}: "
                        f"Vision failed: {error}"
                    )

            else:
                stats["text_only_pages"] += 1

            if extracted_text:
                documents.append(
                    Document(
                        page_content=extracted_text,
                        metadata={
                            "source": Path(file_path).name,
                            "page": page_number
                        }
                    )
                )

    finally:
        pdf.close()

    return documents


def load_document(file_path, stats=None):
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    if not file_path.is_file():
        raise ValueError(
            f"Not a valid file: {file_path}"
        )

    extension = file_path.suffix.lower()

    if extension == ".pdf":
        return load_pdf_with_vision(file_path, stats)

    file_path = str(file_path)

    if extension == ".docx":
        loader = Docx2txtLoader(file_path)

    elif extension in [".txt", ".md"]:
        loader = TextLoader(file_path, encoding="utf-8")

    elif extension == ".pptx":
        loader = UnstructuredPowerPointLoader(file_path)

    elif extension == ".csv":
        loader = CSVLoader(file_path)

    elif extension == ".xlsx":
        loader = UnstructuredExcelLoader(
            file_path,
            mode="elements"
        )

    else:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )

    return loader.load()
