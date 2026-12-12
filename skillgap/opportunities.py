"""Ways to learn a missing skill: workshops, events, courses and certificates.

Curated entries live in data/opportunities.csv (one row per opportunity, edited
by hand, re-read on every request so no restart is needed). For a skill with no
curated entry, search links are returned so the student always has a next step.
"""

from urllib.parse import quote_plus

import pandas as pd

import skillgap

COLUMNS = ["skill", "title", "provider", "type", "url", "location", "note"]


def _search_links(skill: str) -> list[dict]:
    q = quote_plus(skill)
    return [
        {"skill": skill, "title": f"Find {skill} courses and certificates", "provider": "Coursera",
         "type": "Online course", "url": f"https://www.coursera.org/search?query={q}",
         "location": "Online", "note": "", "curated": False},
        {"skill": skill, "title": f"Find {skill} workshops and events in Brunei", "provider": "Web search",
         "type": "Workshop / event", "url": f"https://www.google.com/search?q={quote_plus(skill + ' workshop Brunei')}",
         "location": "Brunei", "note": "", "curated": False},
    ]


def load_curated() -> pd.DataFrame:
    path = skillgap.OPPORTUNITIES
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for col in COLUMNS:
        if col not in df:
            df[col] = ""
    df["skill"] = df["skill"].str.strip().str.lower()
    return df[df["skill"] != ""][COLUMNS]


def for_skills(skills: list[str]) -> list[dict]:
    """One group per skill: curated opportunities first, else search links."""
    curated = load_curated()
    groups = []
    for skill in dict.fromkeys(s.strip().lower() for s in skills if s.strip()):
        rows = curated[curated["skill"] == skill].to_dict("records")
        items = [r | {"curated": True} for r in rows] or _search_links(skill)
        groups.append({"skill": skill, "has_curated": bool(rows), "items": items})
    return groups
