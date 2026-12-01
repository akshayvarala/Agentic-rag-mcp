"""MarkItDown-based document converter with a plain-text fallback."""

import json
from pathlib import Path

from rag.converters.base import ConvertedDocument, DocumentConverter
from rag.errors import ConversionError
from rag.logging import get_logger

log = get_logger("converters.markitdown")

PLAIN_TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".mdown"}


class MarkItDownConverter(DocumentConverter):
    def convert(self, input_path: Path, output_dir: Path) -> ConvertedDocument:
        if not input_path.exists():
            raise ConversionError(f"Input file not found: {input_path}")

        output_dir.mkdir(parents=True, exist_ok=True)
        assets_dir = output_dir / "assets"
        assets_dir.mkdir(exist_ok=True)

        stem = input_path.stem

        markdown_content = self._convert_text(input_path)

        metadata = self._extract_metadata(input_path, markdown_content)

        markdown_path = output_dir / f"{stem}.md"
        markdown_path.write_text(markdown_content, encoding="utf-8")

        metadata_path = output_dir / f"{stem}.json"
        metadata_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")

        log.info("Converted %s -> %s", input_path.name, markdown_path)

        return ConvertedDocument(
            original_path=input_path,
            markdown_path=markdown_path,
            metadata_path=metadata_path,
            assets_dir=assets_dir,
            metadata=metadata,
        )

    def _convert_text(self, input_path: Path) -> str:
        """Convert to markdown using markitdown; fall back to plain-text reading.

        Plain text/markdown files are read directly when they are plain text, so
        ingestion works even without the optional markitdown dependency.
        """
        suffix = input_path.suffix.lower()
        if suffix in PLAIN_TEXT_EXTENSIONS:
            try:
                return input_path.read_text(encoding="utf-8")
            except UnicodeDecodeError as e:
                raise ConversionError(f"Failed to read {input_path.name}: {e}", cause=e) from e

        try:
            from markitdown import MarkItDown

            md = MarkItDown()
            result = md.convert(str(input_path))
            return result.text_content
        except ImportError:
            raise ConversionError(
                "markitdown package not installed. Install with: pip install markitdown[microsoft]"
            )
        except Exception as e:
            raise ConversionError(f"Failed to convert {input_path.name}: {e}", cause=e)

    def _extract_metadata(self, input_path: Path, content: str) -> dict:
        headings = []
        for line in content.splitlines():
            if line.startswith("#"):
                level = len(line) - len(line.lstrip("#"))
                text = line.lstrip("#").strip()
                headings.append({"level": level, "text": text})

        return {
            "source_file": input_path.name,
            "file_type": input_path.suffix.lower(),
            "headings": headings,
        }
