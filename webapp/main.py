"""FastAPI backend + website for the Skill Gap Recommendation System.

Run with:
    uvicorn webapp.main:app --port 8000
then open http://localhost:8000
"""

import base64
import os
import re
import secrets
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

import skillgap
from skillgap import SKILL_SEP, auth, cv, db
from skillgap.evaluate import evaluate
from skillgap.insights import (co_occurring_skills, family_skill_matrix, filter_families,
                               occupations_for_skill, skill_demand)
from skillgap.opportunities import for_skills as opportunities_for
from skillgap.recommender import RELEVANCE_BANDS, TECHNIQUES, technique_label
from skillgap.service import ModelService, native, records
from skillgap.text import parse_user_skills

STATIC = Path(__file__).parent / "static"
PAGES = {
    "/": "home.html",
    "/plan": "plan.html",
    "/dashboard": "index.html",
    "/recommend": "recommend.html",
    "/graduates": "graduates.html",
    "/insights": "insights.html",
    "/jobs": "jobs.html",
    "/labelling": "labelling.html",
    "/evaluation": "evaluation.html",
    "/login": "login.html",
}
SKILL_COLUMNS = {"skills_enriched", "skills_keywords"}

# ---- admin lock (for the public website) ---------------------------------------
# Set SKILLUP_ADMIN_PASSWORD to lock the project tools behind a browser login.
# Unset (e.g. on your own laptop) everything stays open, as before.
ADMIN_PAGES = {p for p in PAGES if p not in ("/", "/plan", "/login")} | {"/docs", "/redoc", "/openapi.json"}
STUDENT_API = {("GET", "/api/meta"), ("POST", "/api/recommend"), ("GET", "/api/opportunities"),
               ("GET", "/api/family-skills"), ("POST", "/api/graduates"), ("POST", "/api/cv/extract"),
               ("GET", "/api/auth/config"), ("GET", "/api/auth/me"), ("POST", "/api/auth/google"),
               ("POST", "/api/auth/signup"), ("POST", "/api/auth/login"), ("POST", "/api/auth/logout"),
               ("DELETE", "/api/auth/account"), ("GET", "/api/me/profile")}
OWN_PROFILE = re.compile(r"^/api/graduates/\d+$")   # GET / PUT with the profile's key


def admin_password() -> str:
    return os.environ.get("SKILLUP_ADMIN_PASSWORD", "")


def admin_email() -> str:
    """The e-mail of the account that is the administrator (SKILLUP_ADMIN_EMAIL), lower case, or ''."""
    return os.environ.get("SKILLUP_ADMIN_EMAIL", "").strip().lower()


def is_admin(request: Request) -> bool:
    email, password = admin_email(), admin_password()
    if not email and not password:
        return True
    if email:
        user = current_user(request)   # the signed-in account from the login cookie
        if user and (user.get("email") or "").strip().lower() == email:
            return True
    if not password:
        return False
    auth = request.headers.get("authorization", "")
    if not auth.lower().startswith("basic "):
        return False
    try:
        given = base64.b64decode(auth[6:]).decode().partition(":")[2]
    except (ValueError, UnicodeDecodeError):
        return False
    return secrets.compare_digest(given.encode(), password.encode())


def student_may_call(method: str, path: str) -> bool:
    return (method, path) in STUDENT_API or (method in ("GET", "PUT") and bool(OWN_PROFILE.match(path)))


def current_user(request: Request) -> dict | None:
    """The signed-in student (from the login cookie), or None."""
    uid = auth.read_session(request.cookies.get(auth.COOKIE))
    return db.get_user(uid) if uid else None


def keeps_records(request: Request) -> bool:
    """Signed-in students and the administrator keep their records on the server.
    A public visitor (not signed in, not admin) keeps nothing there: the plan stays in their browser."""
    return bool(request.state.admin) or current_user(request) is not None


def public_user(user: dict | None) -> dict | None:
    return None if not user else {k: user[k] for k in ("id", "name", "email", "picture")}


def owns_profile(request: Request, graduate: dict, key: str | None) -> bool:
    if request.state.admin:
        return True
    user = current_user(request)
    if user and graduate.get("user_id") == user["id"]:   # a profile saved to their account
        return True
    stored = graduate.get("access_key") or ""
    return bool(key and stored) and secrets.compare_digest(key, stored)


class GoogleLoginIn(BaseModel):
    credential: str = Field(min_length=20, max_length=8000)


class SignupIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    email: str = Field(max_length=254)
    password: str = Field(max_length=auth.PASSWORD_MAX)


class LoginIn(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(max_length=auth.PASSWORD_MAX)


# ---- request bodies -------------------------------------------------------------
class GraduateIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    programme: str = Field("", max_length=160)
    institution: str = Field("", max_length=160)
    graduation_year: int | None = Field(None, ge=1990, le=2100)
    target_family: str = Field("", max_length=120)
    skills: str = Field(min_length=1, max_length=2000)

    @field_validator("name", "skills")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("must not be blank")
        return v.strip()


class RecommendIn(BaseModel):
    skills: str = Field(min_length=1, max_length=2000)
    technique: str = "enriched"
    top_n: int = Field(5, ge=1, le=50)
    families: list[str] = []
    graduate_id: int | None = None


class JobIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    company: str = Field("", max_length=200)
    location: str = Field("", max_length=200)
    onet_family: str = Field("Unclassified", max_length=120)
    onet_occupation: str = Field("", max_length=200)
    url: str = Field("", max_length=500)
    keywords: str = Field("", max_length=2000)
    description: str = Field("", max_length=20000)

    @field_validator("title")
    @classmethod
    def title_not_blank(cls, v):
        if not v.strip():
            raise ValueError("must not be blank")
        return v.strip()


class JudgmentIn(BaseModel):
    relevant: int | None = Field(None, ge=0, le=1)


# ---- app ------------------------------------------------------------------------
def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db.init_db()
        app.state.service = ModelService(db.jobs_frame)
        yield

    app = FastAPI(title="SkillUp API (Skill Gap Recommendation System)", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.middleware("http")
    async def admin_gate(request: Request, call_next):
        path = request.url.path.rstrip("/") or "/"
        request.state.admin = is_admin(request)
        if not request.state.admin:
            if path in ADMIN_PAGES:
                if admin_email():     # sign in with the administrator account on the login page
                    return RedirectResponse("/login", status_code=302)
                return Response("Admin login required.", 401,   # the browser shows its own login box
                                headers={"WWW-Authenticate": 'Basic realm="SkillUp admin"'})
            if path.startswith("/api/") and not student_may_call(request.method, path):
                return JSONResponse({"detail": "admin login required"}, 401)
        return await call_next(request)

    def svc() -> ModelService:
        return app.state.service

    for route, filename in PAGES.items():
        # no-cache: browsers re-check the page on every visit, so updates show up straight away
        app.add_api_route(route, (lambda f=filename: FileResponse(
            STATIC / f, headers={"Cache-Control": "no-cache"})), include_in_schema=False)

    # ---- student accounts (Sign in with Google) ----------------------------------------
    def start_session(request: Request, response: Response, user_id: int):
        secure = (request.headers.get("x-forwarded-proto") or request.url.scheme) == "https"
        response.set_cookie(auth.COOKIE, auth.sign_session(user_id), max_age=auth.SESSION_DAYS * 86400,
                            httponly=True, samesite="lax", secure=secure, path="/")

    @app.get("/api/auth/config")
    def auth_config():
        """Tells the pages whether sign-in is switched on (a Google client ID is set)."""
        return {"google_client_id": auth.client_id() or None, "password_login": True}

    @app.get("/api/auth/me")
    def auth_me(request: Request):
        return {"user": public_user(current_user(request))}

    @app.post("/api/auth/google")
    def auth_google(body: GoogleLoginIn, request: Request, response: Response):
        try:
            who = auth.verify_google_token(body.credential)
        except auth.AuthError as e:
            raise HTTPException(401, str(e))
        user = db.upsert_user(who["sub"], who["email"], who["name"], who["picture"])
        start_session(request, response, user["id"])
        return {"user": public_user(user)}

    def client_key(request: Request, email: str) -> str:
        forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        return f"{forwarded or (request.client.host if request.client else '-')}|{email}"

    @app.post("/api/auth/signup", status_code=201)
    def auth_signup(body: SignupIn, request: Request, response: Response):
        """Create an email-and-password account and sign the student in."""
        name = body.name.strip()
        if not name:
            raise HTTPException(422, "Enter your name.")
        try:
            email = auth.clean_email(body.email)
            auth.check_password_rules(body.password)
        except auth.AuthError as e:
            raise HTTPException(422, str(e))
        user = db.create_password_user(email, name, auth.hash_password(body.password))
        if not user:
            raise HTTPException(409, "There is already an account with this email. Log in instead.")
        start_session(request, response, user["id"])
        return {"user": public_user(user)}

    @app.post("/api/auth/login")
    def auth_login(body: LoginIn, request: Request, response: Response):
        try:
            email = auth.clean_email(body.email)
        except auth.AuthError as e:
            raise HTTPException(422, str(e))
        key = client_key(request, email)
        if auth.throttle.blocked(key):
            raise HTTPException(429, "Too many wrong tries. Wait a few minutes, then try again.")
        user = db.get_password_user(email)
        if not auth.verify_password(body.password, user["password_hash"] if user else None):
            auth.throttle.fail(key)
            raise HTTPException(401, "That email and password don't match.")
        auth.throttle.clear(key)
        db.touch_login(user["id"])
        start_session(request, response, user["id"])
        return {"user": public_user(user)}

    @app.post("/api/auth/logout")
    def auth_logout(response: Response):
        response.delete_cookie(auth.COOKIE, path="/")
        return {"user": None}

    @app.delete("/api/auth/account", status_code=204)
    def auth_delete_account(request: Request, response: Response):
        """Deletes the account and the saved plan and history that belong to it."""
        user = current_user(request)
        if not user:
            raise HTTPException(401, "Log in first.")
        db.delete_user(user["id"])
        response.delete_cookie(auth.COOKIE, path="/")

    @app.get("/api/me/profile")
    def my_profile(request: Request):
        """The signed-in student's saved plan profile and history (null if none yet)."""
        user = current_user(request)
        if not user:
            raise HTTPException(401, "Log in first.")
        g = db.get_profile_for_user(user["id"])
        if g:
            g["history"] = db.list_recommendations(g["id"])
        return {"profile": g}

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return FileResponse(STATIC / "img" / "favicon.ico")

    # ---- metadata & overview dashboard ---------------------------------------
    @app.get("/api/meta")
    def meta():
        jobs = svc().jobs
        return {
            "techniques": [{"name": n, "label": technique_label(n)} for n in TECHNIQUES],
            "families": sorted(jobs["onet_family"].unique().tolist()),
            "popular_skills": svc().model("enriched").popular_skills(300),
            "relevance_bands": [{"min": lo, "label": label} for lo, label in RELEVANCE_BANDS],
            "counts": db.activity_counts(),
        }

    @app.get("/api/dashboard")
    def dashboard():
        jobs = svc().jobs
        graduates = db.list_graduates()
        runs = db.list_recommendations(limit=1000)
        latest = {}
        for r in runs:  # newest first, so the first run seen per graduate is the latest
            if r["graduate_id"] is not None:
                latest.setdefault(r["graduate_id"], r)
        gap_counts = Counter(g["skill"] for r in latest.values() for g in r["skill_gap"][:10])
        programmes = Counter((g["programme"] or "Not stated") for g in graduates)
        return {
            "counts": db.activity_counts(),
            "top_skills": records(skill_demand(jobs, top_n=10)),
            "postings_by_family": [{"family": f, "postings": int(c)} for f, c in
                                   jobs["onet_family"].value_counts().head(10).items()],
            "cohort_skill_gaps": [{"skill": s, "graduates": c} for s, c in gap_counts.most_common(10)],
            "programmes": [{"programme": p, "graduates": c} for p, c in programmes.most_common()],
            "recent_graduates": graduates[:5],
            "recent_runs": [{k: r[k] for k in ("id", "graduate_name", "technique", "created_at")}
                            | {"top_result": r["results"][0]["title"] if r["results"] else None,
                               "top_score": r["results"][0]["score"] if r["results"] else None}
                            for r in runs[:5]],
        }

    # ---- recommendation -------------------------------------------------------------
    @app.post("/api/recommend")
    def recommend(body: RecommendIn, request: Request,
                  x_profile_key: str | None = Header(None)):
        if body.technique not in TECHNIQUES:
            raise HTTPException(400, f"technique must be one of {list(TECHNIQUES)}")
        if body.graduate_id is not None:
            g = db.get_graduate(body.graduate_id)
            if not g or not owns_profile(request, g, x_profile_key):
                raise HTTPException(404, "graduate not found")
        out = svc().recommend(body.skills, body.technique, body.top_n, body.families)
        slim = [{k: r[k] for k in ("job_id", "title", "company", "onet_family", "score",
                                   "relevance", "matched_skills", "missing_skills")}
                for r in out["results"]]
        out["run_id"] = None
        if body.graduate_id is not None or keeps_records(request):   # public visitors' runs are not kept
            out["run_id"] = db.insert_recommendation(
                body.graduate_id, body.technique, body.top_n,
                ", ".join(parse_user_skills(body.skills)), slim, out["skill_gap"])
        return out

    @app.post("/api/cv/extract")
    async def cv_extract(request: Request, filename: str = Query(..., max_length=255)):
        """Skills in an uploaded CV or certificate (raw file as the request body).
        The file is read in memory only and never saved."""
        if int(request.headers.get("content-length") or 0) > cv.MAX_BYTES:
            raise HTTPException(413, "That file is over 5 MB. Try a smaller copy.")
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > cv.MAX_BYTES:
                raise HTTPException(413, "That file is over 5 MB. Try a smaller copy.")
        try:
            text = cv.read_document(filename, bytes(data))
        except cv.DocumentError as e:
            raise HTTPException(422, str(e))
        return {"filename": Path(filename).name, **svc().skills_from_document(text)}

    @app.get("/api/family-skills")
    def family_skills(family: str = Query(..., max_length=120), top_n: int = Query(15, ge=1, le=40)):
        """The skills that postings in one career ask for most, for students who
        don't know which skills their career needs."""
        subset = filter_families(svc().jobs, [family])
        if subset.empty:
            raise HTTPException(404, "career not found")
        demand = skill_demand(subset, "skills_enriched", top_n=None)
        return {"family": family, "postings": len(subset), "distinct_skills": len(demand),
                "skills": records(demand.head(top_n))}

    @app.get("/api/opportunities")
    def opportunities(skills: list[str] = Query(...)):
        """Workshops, events, courses and certificates for the given missing skills."""
        return {"groups": opportunities_for(skills[:20])}

    # ---- graduates (data entry) -------------------------------------------------------
    @app.get("/api/graduates")
    def graduates():
        return db.list_graduates()

    @app.post("/api/graduates", status_code=201)
    def create_graduate(body: GraduateIn, request: Request):
        data = body.model_dump()
        data["skills"] = ", ".join(parse_user_skills(data["skills"]))
        if not data["skills"]:
            raise HTTPException(422, "enter at least one skill")
        if not keeps_records(request):   # a public visitor: nothing is written to the server
            return {"id": None, "stored": False, "access_key": None, "history": [], **data}
        user = current_user(request)
        if user:   # a signed-in student has one profile, tied to their account
            existing = db.get_profile_for_user(user["id"])
            if existing:
                db.update_graduate(existing["id"], data)
                return db.get_graduate(existing["id"])
            return db.get_graduate(db.insert_graduate(data, user_id=user["id"]))
        return db.get_graduate(db.insert_graduate(data))

    @app.get("/api/graduates/{graduate_id}")
    def graduate(graduate_id: int, request: Request, x_profile_key: str | None = Header(None)):
        g = db.get_graduate(graduate_id)
        if not g or not owns_profile(request, g, x_profile_key):
            raise HTTPException(404, "graduate not found")
        g["history"] = db.list_recommendations(graduate_id)
        return g

    @app.put("/api/graduates/{graduate_id}")
    def edit_graduate(graduate_id: int, body: GraduateIn, request: Request,
                      x_profile_key: str | None = Header(None)):
        g = db.get_graduate(graduate_id)
        if not g or not owns_profile(request, g, x_profile_key):
            raise HTTPException(404, "graduate not found")
        data = body.model_dump()
        data["skills"] = ", ".join(parse_user_skills(data["skills"]))
        if not db.update_graduate(graduate_id, data):
            raise HTTPException(404, "graduate not found")
        return db.get_graduate(graduate_id)

    @app.delete("/api/graduates/{graduate_id}", status_code=204)
    def remove_graduate(graduate_id: int):
        if not db.delete_graduate(graduate_id):
            raise HTTPException(404, "graduate not found")

    # ---- jobs (admin data entry) -----------------------------------------------------
    @app.get("/api/jobs")
    def jobs(search: str = "", source: str = "", limit: int = Query(50, le=200), offset: int = 0):
        total, rows = db.list_jobs(search, source, limit, offset)
        return {"total": total, "items": rows}

    @app.post("/api/jobs/preview")
    def preview_job(body: JobIn):
        """Show which skills would be extracted, without saving."""
        return svc().enrich_posting(body.keywords, body.description)

    @app.post("/api/jobs", status_code=201)
    def create_job(body: JobIn):
        skills = svc().enrich_posting(body.keywords, body.description)
        if not skills["enriched_count"]:
            raise HTTPException(422, "no recognised skills in the keywords or description")
        job = body.model_dump(exclude={"keywords"}) | skills | {"source": "admin"}
        job_id = db.insert_job(job)
        svc().refit()
        return db.get_job(job_id)

    @app.get("/api/jobs/{job_id}")
    def job(job_id: int):
        j = db.get_job(job_id)
        if not j:
            raise HTTPException(404, "job not found")
        return j

    @app.delete("/api/jobs/{job_id}", status_code=204)
    def remove_job(job_id: int):
        if not db.delete_job(job_id):
            raise HTTPException(404, "job not found, or it belongs to the original dataset")
        svc().refit()

    # ---- skill demand insights -------------------------------------------------------
    def _subset(families: list[str] | None):
        return filter_families(svc().jobs, families or None)

    def _column(column: str):
        if column not in SKILL_COLUMNS:
            raise HTTPException(400, f"column must be one of {sorted(SKILL_COLUMNS)}")
        return column

    @app.get("/api/insights/demand")
    def demand(families: list[str] = Query(None), column: str = "skills_enriched",
               top_n: int = Query(20, le=200)):
        subset = _subset(families)
        col = _column(column)
        counts = subset[col].str.split(SKILL_SEP, regex=False).str.len()
        return {
            "postings": len(subset),
            "distinct_skills": len(skill_demand(subset, col, top_n=None)),
            "mean_skills": round(float(counts.mean()), 2) if len(subset) else 0,
            "families": int(subset["onet_family"].nunique()),
            "top_skills": records(skill_demand(subset, col, top_n)),
            "postings_by_family": [{"family": f, "postings": int(c)}
                                   for f, c in subset["onet_family"].value_counts().items()],
        }

    @app.get("/api/insights/heatmap")
    def heatmap(families: list[str] = Query(None), column: str = "skills_enriched"):
        return records(family_skill_matrix(_subset(families), _column(column)))

    @app.get("/api/insights/skill")
    def skill_detail(skill: str, families: list[str] = Query(None), column: str = "skills_enriched"):
        subset, col = _subset(families), _column(column)
        demand_all = skill_demand(subset, col, top_n=None).set_index("skill")
        if skill not in demand_all.index:
            raise HTTPException(404, "skill not found in the selected postings")
        row = demand_all.loc[skill]
        return {
            "skill": skill,
            "postings": int(row["postings"]),
            "share_of_postings": float(row["share_of_postings"]),
            "co_occurring": records(co_occurring_skills(subset, skill, col, 12)),
            "occupations": records(occupations_for_skill(subset, skill, col, 10)),
        }

    # ---- relevance labelling (data entry) ----------------------------------------------
    @app.get("/api/judgments")
    def judgments(profile_id: str = "", status: str = "all"):
        j = db.judgments_frame()
        profiles = pd.read_csv(Path(skillgap.EVAL_DIR) / "test_profiles.csv")
        progress = (j.assign(done=j["relevant"].notna())
                    .groupby("profile_id")["done"].agg(["sum", "count"]))
        prof = [{"profile_id": p.profile_id, "graduate_profile": p.graduate_profile,
                 "skills": p.skills, "target_onet_families": p.target_onet_families,
                 "labelled": int(progress.loc[p.profile_id, "sum"]) if p.profile_id in progress.index else 0,
                 "total": int(progress.loc[p.profile_id, "count"]) if p.profile_id in progress.index else 0}
                for p in profiles.itertuples()]
        if profile_id:
            j = j[j["profile_id"] == profile_id]
        if status == "unlabelled":
            j = j[j["relevant"].isna()]
        elif status == "labelled":
            j = j[j["relevant"].notna()]
        return {"profiles": prof, "items": records(j.astype(object).where(j.notna(), None))}

    @app.put("/api/judgments/{profile_id}/{job_id}")
    def label(profile_id: str, job_id: int, body: JudgmentIn):
        if not db.set_judgment(profile_id, job_id, body.relevant):
            raise HTTPException(404, "judgment not found")
        return {"profile_id": profile_id, "job_id": job_id, "relevant": body.relevant}

    @app.post("/api/judgments/export")
    def export_judgments():
        path = Path(skillgap.EVAL_DIR) / "judgments.csv"
        return {"rows": db.export_judgments(path), "path": str(path)}

    # ---- evaluation dashboard --------------------------------------------------------------
    @app.get("/api/evaluation")
    def evaluation(k: int = Query(5, ge=1, le=20)):
        jobs = svc().jobs
        profiles = pd.read_csv(Path(skillgap.EVAL_DIR) / "test_profiles.csv")
        j = db.judgments_frame()
        done = int(j["relevant"].notna().sum())
        proxy = done < len(j)
        per_profile, summary = evaluate(jobs, profiles, j, k=k, proxy=proxy)
        log_path = Path(skillgap.REPORTS_DIR) / "preprocessing_log.csv"
        stats = []
        for name, spec in TECHNIQUES.items():
            m = svc().model(name)
            counts = pd.Series([len(s) for s in m.job_skills])
            stats.append({"technique": spec["label"], "vocabulary": len(m.vocabulary),
                          "mean_skills": round(float(counts.mean()), 2),
                          "single_skill_share": round(float((counts == 1).mean()), 3)})
        per_profile["technique"] = per_profile["technique"].map(technique_label)
        return {
            "k": k,
            "proxy": proxy,
            "labelled": done,
            "total": len(j),
            "summary": [native({"technique": t, **row}) for t, row in summary.to_dict("index").items()],
            "per_profile": records(per_profile),
            "technique_stats": stats,
            "preprocessing": records(pd.read_csv(log_path, keep_default_na=False))
                             if log_path.exists() else [],
        }

    return app


app = create_app()
