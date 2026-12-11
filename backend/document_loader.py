
from pathlib import Path

import pymupdf
from pptx import Presentation
from openpyxl import load_workbook

from langchain_core.documents import Document

from langchain_community.document_loaders import (
    Docx2txtLoader,
    TextLoader,
    CSVLoader
)

from backend.vision.vision_provider import extract_text_from_image


MIN_TEXT_CHARACTERS = 100
MIN_IMAGE_COVERAGE = 0.20


# -----------------------------------------
# PDF VISION DETECTION
# -----------------------------------------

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


# -----------------------------------------
# PDF LOADER WITH VISION
# -----------------------------------------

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

                    # Preserve original PDF text as well.
                    if extracted_text:
                        extracted_text = (
                            vision_text.strip()
                            + "\n\nAdditional PDF text layer:\n"
                            + extracted_text
                        )
                    else:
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


# -----------------------------------------
# POWERPOINT PPTX LOADER
# -----------------------------------------

def load_pptx_document(file_path):

    documents = []

    presentation = Presentation(file_path)

    for slide_number, slide in enumerate(presentation.slides):

        slide_text = []

        for shape in slide.shapes:

            # Extract text from text boxes and shapes.
            if shape.has_text_frame:

                if shape.text.strip():
                    slide_text.append(shape.text.strip())

            # Extract table contents.
            if shape.has_table:

                for row in shape.table.rows:

                    row_data = [
                        cell.text.strip()
                        for cell in row.cells
                    ]

                    if any(row_data):
                        slide_text.append(
                            " | ".join(row_data)
                        )

        extracted_text = "\n".join(slide_text)

        if extracted_text.strip():

            documents.append(
                Document(
                    page_content=extracted_text,
                    metadata={
                        "source": Path(file_path).name,
                        "page": slide_number,
                        "slide": slide_number + 1
                    }
                )
            )

    return documents


# -----------------------------------------
# EXCEL XLSX LOADER
# -----------------------------------------

def load_excel_document(file_path):

    documents = []

    workbook = load_workbook(
        filename=file_path,
        read_only=True,
        data_only=True
    )

    try:

        for sheet_number, sheet in enumerate(workbook.worksheets):

            sheet_rows = []

            for row in sheet.iter_rows(values_only=True):

                row_values = [
                    str(value).strip()
                    for value in row
                    if value is not None
                ]

                if row_values:

                    sheet_rows.append(
                        " | ".join(row_values)
                    )

            extracted_text = "\n".join(sheet_rows)

            if extracted_text.strip():

                documents.append(
                    Document(
                        page_content=(
                            f"Sheet: {sheet.title}\n\n"
                            + extracted_text
                        ),
                        metadata={
                            "source": Path(file_path).name,
                            "page": sheet_number,
                            "sheet": sheet.title
                        }
                    )
                )

    finally:
        workbook.close()

    return documents


# -----------------------------------------
# MAIN DOCUMENT LOADER
# -----------------------------------------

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

    # PDF
    if extension == ".pdf":

        return load_pdf_with_vision(
            file_path,
            stats
        )

    # PPTX
    elif extension == ".pptx":

        return load_pptx_document(file_path)

    # XLSX
    elif extension == ".xlsx":

        return load_excel_document(file_path)

    file_path = str(file_path)

    # DOCX
    if extension == ".docx":

        loader = Docx2txtLoader(file_path)

    # TXT and Markdown
    elif extension in [".txt", ".md"]:

        loader = TextLoader(
            file_path,
            encoding="utf-8"
        )

    # CSV
    elif extension == ".csv":

        loader = CSVLoader(file_path)

    else:

        raise ValueError(
            f"Unsupported file format: {extension}"
        )

    return loader.load()
