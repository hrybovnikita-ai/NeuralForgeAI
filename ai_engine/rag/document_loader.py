import csv
from pathlib import Path


class DocumentLoader:

    SUPPORTED_FORMATS = {
        ".pdf", ".docx", ".txt", ".csv", ".md"
    }

    def load(self, file_path):

        path = Path(file_path)

        if not path.is_file():
            raise FileNotFoundError(path)

        extension = path.suffix.lower()

        if extension not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported format: {extension}"
            )

        if extension == ".pdf":
            text = self.load_pdf(path)

        elif extension == ".docx":
            text = self.load_docx(path)

        elif extension == ".csv":
            text = self.load_csv(path)

        else:
            text = path.read_text(encoding="utf-8-sig")

        if not text.strip():
            raise ValueError("Document is empty")

        return {
            "filename": path.name,
            "format": extension,
            "text": text,
            "characters": len(text),
            "words": len(text.split())
        }

    @staticmethod
    def load_pdf(path):

        import fitz

        with fitz.open(path) as document:
            return "\n\n".join(
                page.get_text()
                for page in document
            )

    @staticmethod
    def load_docx(path):

        from docx import Document

        document = Document(path)

        return "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
        )

    @staticmethod
    def load_csv(path):

        with open(
            path,
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.reader(file)

            return "\n".join(
                " | ".join(row)
                for row in reader
            )


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True)
    args = parser.parse_args()

    loader = DocumentLoader()
    result = loader.load(args.file)

    print("\n===== Document Loader =====")
    print("Filename:", result["filename"])
    print("Format:", result["format"])
    print("Characters:", result["characters"])
    print("Words:", result["words"])

    print("\nContent preview:")
    print(result["text"][:500])