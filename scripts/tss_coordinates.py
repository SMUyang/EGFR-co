"""Coordinate conversions, GTF attribute parsing, and APPRIS classification."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Literal, Tuple

__all__ = [
    "tss0_from_half_open",
    "tss_interval_from_half_open",
    "GtfAttributes",
    "parse_gtf_attributes",
    "ApprisClassification",
    "classify_appriss",
]


def tss0_from_half_open(start: int, end: int, strand: str) -> int:
    """Return the zero-based TSS position for a non-empty half-open interval."""
    if end <= start:
        raise ValueError(
            f"half-open interval must satisfy end > start: start={start}, end={end}"
        )
    if strand == "+":
        return start
    if strand == "-":
        return end - 1
    raise ValueError(f"unsupported strand: {strand}")


def tss_interval_from_half_open(start: int, end: int, strand: str) -> tuple[int, int]:
    """Return the one-base BED0 half-open interval containing the TSS."""
    tss0 = tss0_from_half_open(start, end, strand)
    return tss0, tss0 + 1


_ATTR_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)\s+"((?:[^"\\]|\\.)*)"')


class GtfAttributes:
    """Ordered view of GTF key/value attributes."""

    __slots__ = ("_items",)

    def __init__(self, items: Iterable[Tuple[str, str]] = ()) -> None:
        self._items = tuple(items)

    @property
    def items(self) -> tuple[tuple[str, str], ...]:
        return self._items

    def values(self, key: str) -> tuple[str, ...]:
        return tuple(v for k, v in self._items if k == key)

    def one(self, key: str, default: str = "") -> str:
        for k, v in self._items:
            if k == key:
                return v
        return default


def parse_gtf_attributes(attr_str: str) -> GtfAttributes:
    """Parse a GTF attribute string, preserving every occurrence of a key."""
    return GtfAttributes(_ATTR_RE.findall(attr_str))


ApprisClass = Literal["principal", "alternative", "none"]
_SUPPORTED_RE = re.compile(r"^appris_(principal|alternative)_(\d+)$")


@dataclass(frozen=True)
class ApprisClassification:
    selection_class: ApprisClass
    supported_tags: tuple[str, ...]
    numeric_suffixes: tuple[int, ...]
    unsupported_appris_tags: tuple[str, ...]


def classify_appriss(tags: Iterable[str]) -> ApprisClassification:
    """Classify APPRIS tag collections with provenance, not cross-transcript rank."""
    supported: list[str] = []
    suffixes: list[int] = []
    unsupported: list[str] = []
    for tag in tags:
        match = _SUPPORTED_RE.match(tag)
        if match:
            supported.append(tag)
            suffixes.append(int(match.group(2)))
        elif tag.startswith("appris_"):
            unsupported.append(tag)
    if any(tag.startswith("appris_principal") for tag in supported):
        cls: ApprisClass = "principal"
    elif any(tag.startswith("appris_alternative") for tag in supported):
        cls = "alternative"
    else:
        cls = "none"
    return ApprisClassification(
        selection_class=cls,
        supported_tags=tuple(supported),
        numeric_suffixes=tuple(suffixes),
        unsupported_appris_tags=tuple(unsupported),
    )
