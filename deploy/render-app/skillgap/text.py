"""Parsing, standardisation and extraction of skills.

Skills are treated as whole phrases ("machine learning", not "machine" +
"learning") so that the set-difference skill gap and the TF-IDF vocabulary
both work on the same units a graduate would type.
"""

import ast
import json
import re

import pandas as pd

from .skills import ALIASES

_SPLIT_RE = re.compile(r"[,;|\n]")
_WS_RE = re.compile(r"\s+")


def normalise_skill(raw) -> str:
    """Lowercase, collapse whitespace, strip quotes / trailing punctuation and
    map variant spellings to one canonical skill."""
    skill = _WS_RE.sub(" ", str(raw)).strip().lower()
    skill = skill.strip(" '\"*").rstrip(".,:;-").lstrip("-")
    return ALIASES.get(skill, skill)


def parse_keywords(value) -> list[str]:
    """Turn a Keywords cell (JSON list, Python list or delimited text) into
    a de-duplicated list of normalised skills, preserving order."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []

    if isinstance(value, (list, tuple, set)):
        items = list(value)
    else:
        text = str(value).strip()
        if not text:
            return []
        items = None
        if text[0] in "[(":
            for loader in (json.loads, ast.literal_eval):
                try:
                    parsed = loader(text)
                except (ValueError, SyntaxError):
                    continue
                if isinstance(parsed, (list, tuple)):
                    items = list(parsed)
                    break
        if items is None:
            items = _SPLIT_RE.split(text.strip("[]()"))

    seen, skills = set(), []
    for item in items:
        if isinstance(item, dict):
            item = item.get("name") or item.get("keyword") or ""
        skill = normalise_skill(item)
        if skill and skill not in seen:
            seen.add(skill)
            skills.append(skill)
    return skills


def parse_user_skills(value) -> list[str]:
    """Skills typed by a graduate: comma / semicolon / newline separated."""
    return parse_keywords(value)


# ---- Description text ------------------------------------------------------

# A heading is a whole line in **bold** or starting with '#'.
_HEADING_RE = re.compile(r"^\s*(?:#{1,6}\s*(.+?)|\*\*(.+?)\*\*)\s*:?\s*$")

# Section headings whose body describes the employer, location or benefits
# rather than the job, so skills mentioned there are not job requirements.
_BOILERPLATE_RE = re.compile(
    r"company|about|additional information|location|offer|benefit|welcome|"
    r"equal opportunit|futurestarter|likeabosch|apply|join|success stories|"
    r"make it happen|go fast|part of our|on top of|diversity|why ",
    re.IGNORECASE,
)


def strip_boilerplate(description) -> str:
    """Drop sections whose heading marks employer boilerplate; keep text
    under job-related headings (tasks, qualifications, profile...) and any
    text before the first heading."""
    if not isinstance(description, str):
        return ""
    kept, skipping = [], False
    for line in description.splitlines():
        m = _HEADING_RE.match(line)
        if m:
            heading = (m.group(1) or m.group(2)).strip(" *#:")
            skipping = bool(_BOILERPLATE_RE.search(heading))
            continue
        if not skipping:
            kept.append(line)
    return "\n".join(kept)


class SkillExtractor:
    """Dictionary-based skill extraction: finds known skill phrases in text.

    Phrases are matched case-insensitively on token boundaries, longest
    first, so "sap successfactors" is found as one skill rather than "sap".
    """

    def __init__(self, vocabulary):
        self.vocabulary = sorted({v for v in vocabulary if v}, key=len, reverse=True)
        alternation = "|".join(re.escape(v) for v in self.vocabulary)
        self._pattern = re.compile(
            rf"(?<![\w+#.])(?:{alternation})(?![\w+#])", re.IGNORECASE)

    def extract(self, text) -> list[str]:
        if not isinstance(text, str) or not text:
            return []
        seen, skills = set(), []
        for m in self._pattern.finditer(text):
            skill = normalise_skill(m.group(0))
            if skill not in seen:
                seen.add(skill)
                skills.append(skill)
        return skills
