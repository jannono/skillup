"""SQLite storage for the website.

Tables
    jobs              matching pool: the cleaned dataset plus postings added by an admin
    graduates         graduate profiles entered through the website
    recommendations   every recommendation run, with its results (history)
    judgments         relevance labels for the evaluation pool

On first start the database is seeded from the pipeline outputs
(data/processed/jobs_clean.csv and data/eval/judgments.csv).
"""

import json
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import skillgap

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id                 INTEGER PRIMARY KEY,
    title              TEXT NOT NULL,
    company            TEXT DEFAULT '',
    location           TEXT DEFAULT '',
    category           TEXT DEFAULT '',
    onet_code          TEXT DEFAULT '',
    onet_family        TEXT DEFAULT 'Unclassified',
    onet_occupation    TEXT DEFAULT '',
    url                TEXT DEFAULT '',
    description        TEXT DEFAULT '',
    keyword_count      INTEGER DEFAULT 0,
    enriched_count     INTEGER DEFAULT 0,
    skills_keywords    TEXT DEFAULT '',
    skills_description TEXT DEFAULT '',
    skills_enriched    TEXT DEFAULT '',
    source             TEXT NOT NULL DEFAULT 'dataset',   -- 'dataset' | 'admin'
    created_at         TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS graduates (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT NOT NULL,
    programme       TEXT DEFAULT '',
    institution     TEXT DEFAULT '',
    graduation_year INTEGER,
    target_family   TEXT DEFAULT '',
    skills          TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    access_key      TEXT DEFAULT ''   -- secret the student's browser keeps to reopen the profile
);
CREATE TABLE IF NOT EXISTS users (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    google_sub  TEXT NOT NULL UNIQUE,   -- Google's stable id, or 'email:<address>' for password accounts
    email       TEXT NOT NULL,
    name        TEXT NOT NULL,
    picture     TEXT DEFAULT '',
    created_at  TEXT NOT NULL,
    last_login  TEXT NOT NULL,
    password_hash TEXT DEFAULT ''       -- salted scrypt hash; empty for Google accounts
);
CREATE TABLE IF NOT EXISTS recommendations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    graduate_id INTEGER REFERENCES graduates(id) ON DELETE CASCADE,
    technique   TEXT NOT NULL,
    top_n       INTEGER NOT NULL,
    skills      TEXT NOT NULL,
    results     TEXT NOT NULL,      -- JSON list of recommended jobs
    skill_gap   TEXT NOT NULL,      -- JSON list of {skill, needed_by_jobs}
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS judgments (
    profile_id      TEXT NOT NULL,
    job_id          INTEGER NOT NULL,
    title           TEXT,
    onet_family     TEXT,
    onet_occupation TEXT,
    skills          TEXT,
    url             TEXT,
    retrieved_by    TEXT,
    suggested       INTEGER,
    relevant        INTEGER,         -- 1 / 0, NULL = not labelled yet
    labelled_at     TEXT,
    PRIMARY KEY (profile_id, job_id)
);
"""

JOB_COLUMNS = ["id", "title", "company", "location", "category", "onet_code", "onet_family",
               "onet_occupation", "url", "description", "keyword_count", "enriched_count",
               "skills_keywords", "skills_description", "skills_enriched", "source"]


def db_path() -> Path:
    return Path(os.environ.get("SKILLGAP_DB", skillgap.PROJECT_ROOT / "data" / "app.db"))


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect():
    conn = sqlite3.connect(db_path())
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> dict:
    """Create tables and seed them from the pipeline outputs if empty."""
    db_path().parent.mkdir(parents=True, exist_ok=True)
    seeded = {}
    with connect() as conn:
        conn.executescript(SCHEMA)
        grad_cols = {r["name"] for r in conn.execute("PRAGMA table_info(graduates)")}
        if "access_key" not in grad_cols:   # databases created before profile keys existed
            conn.execute("ALTER TABLE graduates ADD COLUMN access_key TEXT DEFAULT ''")
        if "user_id" not in grad_cols:      # databases created before accounts existed
            conn.execute("ALTER TABLE graduates ADD COLUMN user_id INTEGER REFERENCES users(id) ON DELETE SET NULL")
        user_cols = {r["name"] for r in conn.execute("PRAGMA table_info(users)")}
        if "password_hash" not in user_cols:   # databases created before email login existed
            conn.execute("ALTER TABLE users ADD COLUMN password_hash TEXT DEFAULT ''")
        if conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0:
            path = Path(skillgap.PROCESSED_DATA)
            if not path.exists():
                raise RuntimeError(f"{path} not found: run `python -m skillgap.preprocess` first.")
            jobs = pd.read_csv(path, keep_default_na=False).rename(columns={"job_id": "id"})
            jobs["source"] = "dataset"
            jobs["created_at"] = now()
            cols = [c for c in JOB_COLUMNS if c in jobs.columns] + ["created_at"]
            conn.executemany(
                f"INSERT INTO jobs ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                jobs[cols].itertuples(index=False, name=None))
            seeded["jobs"] = len(jobs)
        if conn.execute("SELECT COUNT(*) FROM judgments").fetchone()[0] == 0:
            path = Path(skillgap.EVAL_DIR) / "judgments.csv"
            if path.exists():
                j = pd.read_csv(path, keep_default_na=False)
                j["relevant"] = pd.to_numeric(j["relevant"], errors="coerce")
                rows = [(r.profile_id, int(r.job_id), r.title, r.onet_family, r.onet_occupation,
                         r.skills, getattr(r, "url", ""), r.retrieved_by, int(r.suggested),
                         None if pd.isna(r.relevant) else int(r.relevant))
                        for r in j.itertuples(index=False)]
                conn.executemany(
                    "INSERT INTO judgments (profile_id, job_id, title, onet_family, onet_occupation,"
                    " skills, url, retrieved_by, suggested, relevant) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    rows)
                seeded["judgments"] = len(rows)
    return seeded


# ---- jobs ---------------------------------------------------------------------
def jobs_frame() -> pd.DataFrame:
    """All jobs as the DataFrame layout the recommender expects."""
    with connect() as conn:
        df = pd.read_sql_query(f"SELECT {', '.join(JOB_COLUMNS)} FROM jobs ORDER BY id", conn)
    return df.rename(columns={"id": "job_id"}).fillna("")


def insert_job(job: dict) -> int:
    cols = [c for c in JOB_COLUMNS if c != "id" and c in job] + ["created_at"]
    values = [job[c] for c in cols[:-1]] + [now()]
    with connect() as conn:
        cur = conn.execute(
            f"INSERT INTO jobs ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", values)
        return cur.lastrowid


def get_job(job_id: int) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return dict(row) if row else None


def delete_job(job_id: int) -> bool:
    with connect() as conn:
        return conn.execute("DELETE FROM jobs WHERE id = ? AND source = 'admin'",
                            (job_id,)).rowcount > 0


def list_jobs(search: str = "", source: str = "", limit: int = 50, offset: int = 0):
    where, params = [], []
    if search:
        where.append("(title LIKE ? OR skills_enriched LIKE ? OR company LIKE ?)")
        params += [f"%{search}%"] * 3
    if source:
        where.append("source = ?")
        params.append(source)
    clause = f"WHERE {' AND '.join(where)}" if where else ""
    with connect() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM jobs {clause}", params).fetchone()[0]
        rows = conn.execute(
            f"SELECT id, title, company, location, onet_family, skills_enriched, source, created_at "
            f"FROM jobs {clause} ORDER BY source = 'admin' DESC, id DESC LIMIT ? OFFSET ?",
            params + [limit, offset]).fetchall()
    return total, [dict(r) for r in rows]


# ---- graduates & recommendations ---------------------------------------------
def insert_graduate(g: dict, user_id: int | None = None) -> int:
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO graduates (name, programme, institution, graduation_year, target_family,"
            " skills, created_at, access_key, user_id) VALUES (?,?,?,?,?,?,?,?,?)",
            (g["name"], g.get("programme", ""), g.get("institution", ""),
             g.get("graduation_year"), g.get("target_family", ""), g["skills"], now(),
             secrets.token_urlsafe(16), user_id))
        return cur.lastrowid


# ---- accounts -------------------------------------------------------------------
def upsert_user(sub: str, email: str, name: str, picture: str = "") -> dict:
    """Create the account on first Google sign-in, otherwise refresh its details."""
    with connect() as conn:
        conn.execute(
            "INSERT INTO users (google_sub, email, name, picture, created_at, last_login)"
            " VALUES (?,?,?,?,?,?) ON CONFLICT(google_sub) DO UPDATE SET"
            " email=excluded.email, name=excluded.name, picture=excluded.picture,"
            " last_login=excluded.last_login",
            (sub, email, name, picture, now(), now()))
        row = conn.execute("SELECT * FROM users WHERE google_sub = ?", (sub,)).fetchone()
    return dict(row)


def create_password_user(email: str, name: str, password_hash: str) -> dict | None:
    """Create an email-and-password account. None if the email is already registered."""
    with connect() as conn:
        if conn.execute("SELECT 1 FROM users WHERE lower(email) = ?", (email,)).fetchone():
            return None
        cur = conn.execute(
            "INSERT INTO users (google_sub, email, name, picture, created_at, last_login, password_hash)"
            " VALUES (?,?,?,?,?,?,?)", (f"email:{email}", email, name, "", now(), now(), password_hash))
        row = conn.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
    return dict(row)


def get_password_user(email: str) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE google_sub = ?", (f"email:{email}",)).fetchone()
    return dict(row) if row else None


def touch_login(user_id: int) -> None:
    with connect() as conn:
        conn.execute("UPDATE users SET last_login = ? WHERE id = ?", (now(), user_id))


def get_user(user_id: int) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(row) if row else None


def get_profile_for_user(user_id: int) -> dict | None:
    """The student's saved plan profile (one per account)."""
    with connect() as conn:
        row = conn.execute("SELECT * FROM graduates WHERE user_id = ? ORDER BY id LIMIT 1",
                           (user_id,)).fetchone()
    return dict(row) if row else None


def delete_user(user_id: int) -> bool:
    """Delete the account and the plan profile (and its history) that belongs to it."""
    with connect() as conn:
        conn.execute("DELETE FROM graduates WHERE user_id = ?", (user_id,))
        return conn.execute("DELETE FROM users WHERE id = ?", (user_id,)).rowcount > 0


def update_graduate(graduate_id: int, g: dict) -> bool:
    with connect() as conn:
        return conn.execute(
            "UPDATE graduates SET name=?, programme=?, institution=?, graduation_year=?,"
            " target_family=?, skills=? WHERE id=?",
            (g["name"], g.get("programme", ""), g.get("institution", ""), g.get("graduation_year"),
             g.get("target_family", ""), g["skills"], graduate_id)).rowcount > 0


def get_graduate(graduate_id: int) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM graduates WHERE id = ?", (graduate_id,)).fetchone()
    return dict(row) if row else None


def list_graduates() -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT g.*, COUNT(r.id) AS runs, MAX(r.created_at) AS last_run "
            "FROM graduates g LEFT JOIN recommendations r ON r.graduate_id = g.id "
            "GROUP BY g.id ORDER BY g.id DESC").fetchall()
    return [dict(r) for r in rows]


def delete_graduate(graduate_id: int) -> bool:
    with connect() as conn:
        return conn.execute("DELETE FROM graduates WHERE id = ?", (graduate_id,)).rowcount > 0


def insert_recommendation(graduate_id, technique, top_n, skills, results, gap) -> int:
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO recommendations (graduate_id, technique, top_n, skills, results,"
            " skill_gap, created_at) VALUES (?,?,?,?,?,?,?)",
            (graduate_id, technique, top_n, skills, json.dumps(results), json.dumps(gap), now()))
        return cur.lastrowid


def list_recommendations(graduate_id: int | None = None, limit: int = 50) -> list[dict]:
    sql = ("SELECT r.*, g.name AS graduate_name FROM recommendations r "
           "LEFT JOIN graduates g ON g.id = r.graduate_id")
    params = []
    if graduate_id is not None:
        sql += " WHERE r.graduate_id = ?"
        params.append(graduate_id)
    sql += " ORDER BY r.id DESC LIMIT ?"
    params.append(limit)
    with connect() as conn:
        rows = conn.execute(sql, params).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["results"] = json.loads(d["results"])
        d["skill_gap"] = json.loads(d["skill_gap"])
        out.append(d)
    return out


def activity_counts() -> dict:
    with connect() as conn:
        one = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
        return {
            "jobs": one("SELECT COUNT(*) FROM jobs"),
            "jobs_admin": one("SELECT COUNT(*) FROM jobs WHERE source = 'admin'"),
            "graduates": one("SELECT COUNT(*) FROM graduates"),
            "recommendations": one("SELECT COUNT(*) FROM recommendations"),
            "judgments": one("SELECT COUNT(*) FROM judgments"),
            "judgments_labelled": one("SELECT COUNT(*) FROM judgments WHERE relevant IS NOT NULL"),
        }


# ---- judgments -----------------------------------------------------------------
def judgments_frame() -> pd.DataFrame:
    with connect() as conn:
        df = pd.read_sql_query("SELECT * FROM judgments ORDER BY profile_id, job_id", conn)
    df["relevant"] = df["relevant"].astype("Int64")
    return df


def set_judgment(profile_id: str, job_id: int, relevant: int | None) -> bool:
    with connect() as conn:
        return conn.execute(
            "UPDATE judgments SET relevant = ?, labelled_at = ? WHERE profile_id = ? AND job_id = ?",
            (relevant, now() if relevant is not None else None, profile_id, job_id)).rowcount > 0


def export_judgments(path: Path) -> int:
    df = judgments_frame()
    cols = ["profile_id", "job_id", "title", "onet_family", "onet_occupation", "skills",
            "url", "retrieved_by", "suggested", "relevant"]
    df[cols].to_csv(path, index=False)
    return len(df)
