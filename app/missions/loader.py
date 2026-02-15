# app/missions/loader.py
from __future__ import annotations

from dataclasses import fields
from typing import Any, Dict, List, Optional
import yaml
from dataclasses import dataclass, field


@dataclass
class ProblematicQuestion:
    id: str
    q: str
    kind: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    expected_format: Optional[str] = None
    required: bool = False
    examples: List[str] = field(default_factory=list)


@dataclass
class Problematic:
    prompt: str = ""
    questions: List[ProblematicQuestion] = field(default_factory=list)


@dataclass
class Mission:
    id: str
    title: str
    level: str
    domain: str
    story: str
    question: str

    data: List[str] = field(default_factory=list)
    constraints: List[str] = field(default_factory=list)
    expected_tags: List[str] = field(default_factory=list)
    hints: List[str] = field(default_factory=list)

    problematic: Optional[Problematic] = None


@dataclass
class Family:
    id: str
    title: str
    description: str
    missions: List[Mission] = field(default_factory=list)


@dataclass
class Track:
    id: str
    title: str
    description: str
    families: List[Family] = field(default_factory=list)


@dataclass
class Library:
    id: str
    title: str
    tracks: List[Track] = field(default_factory=list)

def _allowed_keys(cls) -> set[str]:
    return {f.name for f in fields(cls)}


_MISSION_KEYS = _allowed_keys(Mission)


def _parse_problematic(obj: Any) -> Optional[Problematic]:
    if not isinstance(obj, dict):
        return None

    prompt = str(obj.get("prompt") or "").strip()
    qlist = obj.get("questions") or []
    questions: List[ProblematicQuestion] = []

    if isinstance(qlist, list):
        for i, q in enumerate(qlist):
            if not isinstance(q, dict):
                continue

            qid = str(q.get("id") or f"q{i+1}").strip()
            qq = str(q.get("q") or q.get("question") or "").strip()
            if not qq:
                continue

            kind = q.get("kind")
            kind = str(kind).strip() if kind is not None else None

            tags_raw = q.get("tags") or []
            tags: List[str] = []
            if isinstance(tags_raw, list):
                tags = [str(t).strip() for t in tags_raw if str(t).strip()]

            expected_format = q.get("expected_format")
            expected_format = str(expected_format).strip() if expected_format is not None else None

            required = bool(q.get("required", False))

            examples_raw = q.get("examples") or []
            examples: List[str] = []
            if isinstance(examples_raw, list):
                examples = [str(x).strip() for x in examples_raw if str(x).strip()]

            questions.append(
                ProblematicQuestion(
                    id=qid,
                    q=qq,
                    kind=kind,
                    tags=tags,
                    expected_format=expected_format,
                    required=required,
                    examples=examples,
                )
            )

    return Problematic(prompt=prompt, questions=questions)


def load_library(path: str) -> Library:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    tracks: List[Track] = []

    for tr in raw.get("tracks", []) or []:
        if not isinstance(tr, dict):
            continue

        families: List[Family] = []
        for fam in tr.get("families", []) or []:
            if not isinstance(fam, dict):
                continue

            missions: List[Mission] = []
            for mi in fam.get("missions", []) or []:
                if not isinstance(mi, dict):
                    continue

                mi2: Dict[str, Any] = dict(mi)

                # Parse problematic
                if "problematic" in mi2:
                    mi2["problematic"] = _parse_problematic(mi2.get("problematic"))

                # Backward compat: ensure question exists
                if not mi2.get("question") and mi2.get("problematic"):
                    pb: Problematic = mi2["problematic"]
                    mi2["question"] = pb.prompt or "Réponds aux questions ci-dessous."

                # Drop unknown keys to avoid Mission(**mi2) exploding
                mi2 = {k: v for k, v in mi2.items() if k in _MISSION_KEYS}

                missions.append(Mission(**mi2))

            families.append(
                Family(
                    id=str(fam["id"]),
                    title=str(fam.get("title", fam["id"])),
                    description=str(fam.get("description", "")),
                    missions=missions,
                )
            )

        tracks.append(
            Track(
                id=str(tr["id"]),
                title=str(tr.get("title", tr["id"])),
                description=str(tr.get("description", "")),
                families=families,
            )
        )

    return Library(
        id=str(raw.get("id", "ai")),
        title=str(raw.get("title", "AI Library")),
        tracks=tracks,
    )


def list_tracks(lib: Library) -> List[Track]:
    return lib.tracks


def list_families(lib: Library, track_id: str) -> List[Family]:
    for t in lib.tracks:
        if t.id == track_id:
            return t.families
    return []


def list_missions(lib: Library, track_id: str, family_id: str) -> List[Mission]:
    for t in lib.tracks:
        if t.id != track_id:
            continue
        for f in t.families:
            if f.id == family_id:
                return f.missions
    return []
