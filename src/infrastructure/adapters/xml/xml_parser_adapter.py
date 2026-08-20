from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

from lxml import etree

from src.application.ports.xml_parser import IXMLParser
from src.domain.entities.pericope import Pericope
from src.domain.value_objects.gospel_source import GospelSource
from src.domain.value_objects.scripture_reference import (
    ScriptureRange,
    ScriptureReference,
)
from src.domain.value_objects.source_metadata import SourceMetadata
from src.domain.value_objects.timeline_position import CertaintyLevel, TimelinePosition
from src.domain.value_objects.verse import Verse


@dataclass
class XMLParserAdapter(IXMLParser):
    """
    Converte arquivos XML estruturados em entidades de perícopes.
    """

    base_path: Optional[Path] = None
    encoding: str = "utf-8"

    def __post_init__(self) -> None:
        if isinstance(self.base_path, str):
            self.base_path = Path(self.base_path)
        if self.base_path is not None:
            self.base_path = self.base_path.expanduser().resolve()

    def parse(self, file_path: Path | str) -> List[Pericope]:
        """Converte um único arquivo retornando os perícopes descobertos."""
        xml_path = self._resolve_path(file_path)
        if not xml_path.exists():
            raise FileNotFoundError(f"XML file not found: {xml_path}")
        tree = etree.parse(str(xml_path))
        root = tree.getroot()
        metadata = self._extract_metadata(root)
        gospel_source = GospelSource.from_string(root.attrib.get("book", metadata.book))
        pericopes: List[Pericope] = []
        narrative_sequence = 0
        for pericope_element in root.xpath("//pericope"):
            narrative_sequence += 1
            verses = self._collect_verses(root, pericope_element)
            if not verses:
                continue
            title = pericope_element.attrib.get("title", "")
            start_ref = ScriptureReference(
                chapter=int(pericope_element.attrib["start_chapter"]),
                verse=int(pericope_element.attrib["start_verse"]),
            )
            end_ref = ScriptureReference(
                chapter=int(pericope_element.attrib["end_chapter"]),
                verse=int(pericope_element.attrib["end_verse"]),
            )
            pericope = Pericope(
                pericope_id=Pericope.build_id(gospel_source, start_ref, end_ref),
                gospel_source=gospel_source,
                title=title,
                scripture_range=ScriptureRange(start=start_ref, end=end_ref),
                verses=verses,
                narrative_sequence=narrative_sequence,
                metadata=metadata,
                timeline_position=TimelinePosition(
                    sequence=narrative_sequence,
                    relative_day=None,
                    certainty_level=CertaintyLevel.UNKNOWN,
                ),
            )
            pericopes.append(pericope)
        return pericopes

    def _resolve_path(self, file_path: Path | str) -> Path:
        candidate = Path(file_path)
        if not candidate.is_absolute() and self.base_path is not None:
            candidate = (self.base_path / candidate).resolve()
        return candidate

    def _extract_metadata(self, root: etree._Element) -> SourceMetadata:
        translation = root.attrib.get("translation", "unknown")
        book = root.attrib.get("book", "unknown")
        copyright_text = root.findtext("copyright")
        return SourceMetadata(
            translation=translation,
            book=book,
            language=root.attrib.get("language"),
            copyright=copyright_text.strip() if copyright_text else None,
        )

    def _collect_verses(
        self, root: etree._Element, pericope_element: etree._Element
    ) -> List[Verse]:
        """Coleta os versículos pertencentes ao elemento de perícopes fornecido."""
        start_chapter = int(pericope_element.attrib["start_chapter"])
        start_verse = int(pericope_element.attrib["start_verse"])
        end_chapter = int(pericope_element.attrib["end_chapter"])
        end_verse = int(pericope_element.attrib["end_verse"])
        verses: List[Verse] = []
        for chapter_element in root.findall("chapter"):
            chapter_number = int(chapter_element.attrib["number"])
            if chapter_number < start_chapter or chapter_number > end_chapter:
                continue
            chapter_start = start_verse if chapter_number == start_chapter else 1
            chapter_end = end_verse if chapter_number == end_chapter else None
            for verse_element in chapter_element.findall("verse"):
                verse_number = int(verse_element.attrib["number"])
                if verse_number < chapter_start:
                    continue
                if chapter_end is not None and verse_number > chapter_end:
                    break
                text = (verse_element.text or "").strip()
                if not text:
                    continue
                verses.append(
                    Verse(
                        chapter=chapter_number,
                        number=verse_number,
                        text=text,
                    )
                )
        return verses

    def parse_many(self, file_paths: Sequence[Path | str]) -> List[Pericope]:
        """Converte múltiplos arquivos agregando seus perícopes."""
        aggregated: List[Pericope] = []
        for path in file_paths:
            aggregated.extend(self.parse(path))
        return aggregated

    def parse_directory(self, directory: Path | str) -> List[Pericope]:
        """Converte todos os arquivos XML encontrados em uma árvore de diretórios."""
        base_dir = self._resolve_path(directory)
        if not base_dir.is_dir():
            raise NotADirectoryError(f"Directory not found: {base_dir}")
        pericopes: List[Pericope] = []
        for xml_path in sorted(base_dir.rglob("*.xml")):
            pericopes.extend(self.parse(xml_path))
        return pericopes
