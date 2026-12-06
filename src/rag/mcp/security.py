"""Path sandboxing and input validation for MCP server."""

from pathlib import Path, PurePosixPath, PureWindowsPath

from rag.errors import SecurityError
from rag.logging import get_logger

log = get_logger("mcp.security")


def validate_path(file_path: str, allowed_dir: Path) -> Path:
    """Resolve a relative path inside the allowed input directory.

    Absolute paths are rejected outright and ``..`` segments are refused, so
    documents must live under the sandboxed allowed input directory.
    """
    if not file_path or not file_path.strip():
        raise SecurityError("Path cannot be empty")

    if "\x00" in file_path:
        raise SecurityError("Path contains null bytes")

    raw = Path(file_path)
    if (
        raw.is_absolute()
        or PurePosixPath(file_path).is_absolute()
        or PureWindowsPath(file_path).is_absolute()
    ):
        raise SecurityError(f"Absolute paths not allowed: {file_path}")

    normalized = file_path.replace("\\", "/")
    if ".." in normalized.split("/"):
        raise SecurityError(f"Path traversal not allowed: {file_path}")

    allowed_resolved = Path(allowed_dir).resolve()
    resolved = (allowed_resolved / file_path).resolve()
    try:
        resolved.relative_to(allowed_resolved)
    except ValueError as e:
        # Symlink escape or other containment breakage
        raise SecurityError(f"Path traversal not allowed: {file_path}") from e

    if not resolved.exists():
        raise SecurityError(f"File not found: {file_path}")

    return resolved


def validate_file_size(path: Path, max_size_mb: int = 100) -> None:
    if path.exists() and path.is_file():
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > max_size_mb:
            raise SecurityError(f"File too large: {size_mb:.1f}MB (max: {max_size_mb}MB)")


def validate_query(query: str, max_length: int = 10000) -> None:
    if not query or not query.strip():
        raise SecurityError("Query cannot be empty")
    if len(query) > max_length:
        raise SecurityError(f"Query too long: {len(query)} chars (max: {max_length})")
