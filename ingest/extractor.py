import os
import pdfplumber
import pytesseract
from PIL import Image
from pdf2image import convert_from_path
import docx
import tempfile

# Extract text and tables from a PDF using pdfplumber
def extract_text_and_tables(pdf_path):
    extracted_text = []
    extracted_tables = []

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                extracted_text.append(text)

            tables = page.extract_tables()
            for table in tables:
                extracted_tables.append(table)

    return "\n\n".join(extracted_text), extracted_tables


# Perform OCR on images extracted from a PDF
def extract_images_and_ocr(pdf_path):
    ocr_texts = []
    with tempfile.TemporaryDirectory() as tempdir:
        images = convert_from_path(pdf_path, output_folder=tempdir)
        for i, image in enumerate(images):
            img_path = os.path.join(tempdir, f"page_{i}.png")
            image.save(img_path, "PNG")
            with Image.open(img_path) as img:
                ocr_text = pytesseract.image_to_string(img)
            if ocr_text.strip():
                ocr_texts.append(ocr_text.strip())
    return "\n\n".join(ocr_texts)


# Extract text from .docx file
def extract_text_from_docx(path):
    doc = docx.Document(path)
    return "\n".join([para.text for para in doc.paragraphs if para.text.strip()])


# Extract text from .txt file
def extract_text_from_txt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# Unified function to extract text from any supported file type
def extract_text_from_file(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        text, tables = extract_text_and_tables(file_path)
        ocr_text = extract_images_and_ocr(file_path)

        full_text = "\n\n[Extracted Text]\n" + text
        full_text += "\n\n[Extracted OCR Text from Images]\n" + ocr_text

        # Safe join for table rows (handle None values)
        for i, table in enumerate(tables):
            table_text = "\n".join([
            " | ".join(cell if cell is not None else "" for cell in row)
            for row in table if row
            ])
            full_text += f"\n\n[Extracted Table {i + 1}]\n{table_text}"


        return full_text

    elif ext == ".docx":
        return extract_text_from_docx(file_path)

    elif ext == ".txt":
        return extract_text_from_txt(file_path)

    else:
        raise ValueError("Unsupported file format")
