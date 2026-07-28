from __future__ import annotations

import csv
import json
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET


class FileTool:
    def __init__(self, workspace_root: str | Path = ".") -> None:
        self.workspace_root = Path(workspace_root)

    def extract_from_context(self, context: str, max_chars: int = 6000) -> str:
        path = self._find_path(context)
        if not path:
            return "FileTool: no attached file path was found in context."
        if not path.exists():
            return f"FileTool: attached file was not found: {path}"
        try:
            text = self.extract_text(path, max_chars=max_chars)
        except Exception as exc:
            return f"FileTool: failed to read {path}: {exc}"
        return f"FileTool extracted from {path}:\n{text[:max_chars]}"

    def extract_text(self, path: Path, max_chars: int = 6000) -> str:
        suffix = path.suffix.lower()
        if suffix in {".txt", ".md", ".py", ".json", ".jsonld"}:
            raw = path.read_text(encoding="utf-8", errors="ignore")
            if suffix in {".json", ".jsonld"}:
                try:
                    return json.dumps(json.loads(raw), ensure_ascii=False, indent=2)[:max_chars]
                except json.JSONDecodeError:
                    return raw[:max_chars]
            return raw[:max_chars]
        if suffix == ".csv":
            return self._read_csv(path, max_chars)
        if suffix == ".docx":
            return self._read_docx(path, max_chars)
        return f"Unsupported file type for first-version FileTool: {suffix}"

    def _read_csv(self, path: Path, max_chars: int) -> str:
        rows: list[str] = []
        with path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.reader(f)
            for index, row in enumerate(reader):
                rows.append("\t".join(row))
                if index >= 80 or sum(len(item) for item in rows) > max_chars:
                    break
        return "\n".join(rows)[:max_chars]

    def _read_docx(self, path: Path, max_chars: int) -> str:
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        with zipfile.ZipFile(path) as zf:
            xml = zf.read("word/document.xml")
        root = ET.fromstring(xml)
        paragraphs: list[str] = []
        for para in root.findall(".//w:p", ns):
            text = "".join(node.text or "" for node in para.findall(".//w:t", ns)).strip()
            if text:
                paragraphs.append(text)
            if sum(len(item) for item in paragraphs) > max_chars:
                break
        return "\n".join(paragraphs)[:max_chars]

    def _find_path(self, context: str) -> Path | None:
        match = re.search(r"Attached file:\s*([^\n]+)", context)
        if not match:
            return None
        raw = match.group(1).strip()
        direct = Path(raw)
        if direct.is_absolute():
            return direct
        candidate = self.workspace_root / raw
        if candidate.exists():
            return candidate
        matches = list(self.workspace_root.rglob(Path(raw).name))
        return matches[0] if matches else candidate
