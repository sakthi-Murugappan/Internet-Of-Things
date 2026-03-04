from pypdf import PdfReader

def extract_text_from_pdf(file_path: str) -> str:
    try:
        reader = PdfReader(file_path)
        text = ""

        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"

        # Clean extra whitespace
        text = " ".join(text.split())

        return text

    except Exception as e:
        return f"Error extracting PDF: {str(e)}"