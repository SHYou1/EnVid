"""Filename convention shared by CSV generation and evaluation."""

from pathlib import Path
import re


def generation_stem(image: Path, prompt: str) -> str:
    stem = re.sub(r"[^\w\s-]", "", prompt or image.stem).strip().replace(" ", "_")
    return stem[:100] or "empty"
