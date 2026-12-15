"""End-to-end API tests for the website, on the synthetic fixtures and a
temporary SQLite database."""

import base64
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import skillgap
from skillgap import auth
from skillgap.evaluate import build_pool
from skillgap.preprocess import run_pipeline


@pytest.fixture
def client(raw, tmp_path, monkeypatch):
    clean, log = run_pipeline(raw)
    reports, eval_dir = tmp_path / "reports", tmp_path / "eval"
    reports.mkdir()
    eval_dir.mkdir()
    clean.to_csv(tmp_path / "jobs_clean.csv", index=False)
    log.to_csv(reports / "preprocessing_log.csv", index=False)
    profiles = pd.DataFrame({
        "profile_id": ["P01", "P02"],
        "graduate_profile": ["Data graduate", "Finance graduate"],
        "skills": ["python, sql, excel", "accounting, excel, sap"],
        "target_onet_families": ["Computer and Mathematical", "Business and Financial Operations"],
    })
    profiles.to_csv(eval_dir / "test_profiles.csv", index=False)
    build_pool(clean, profiles, k=3).to_csv(eval_dir / "judgments.csv", index=False)

    monkeypatch.setattr(skillgap, "PROCESSED_DATA", tmp_path / "jobs_clean.csv")
    monkeypatch.setattr(skillgap, "REPORTS_DIR", reports)
    monkeypatch.setattr(skillgap, "EVAL_DIR", eval_dir)
    monkeypatch.setenv("SKILLGAP_DB", str(tmp_path / "app.db"))

    from webapp.main import create_app
    with TestClient(create_app()) as c:
        yield c


GRAD = {"name": "Aisyah", "programme": "BSc Data Analytics", "institution": "UBD",
        "graduation_year": 2026, "target_family": "Computer and Mathematical",
        "skills": "Python, SQL, quantum knitting"}


def test_pages_are_served(client):
    for path in ["/", "/plan", "/login", "/dashboard", "/recommend", "/graduates", "/insights", "/jobs", "/labelling", "/evaluation",
                 "/static/js/common.js", "/static/css/app.css"]:
        assert client.get(path).status_code == 200, path


def test_opportunities_curated_and_fallback(client, tmp_path, monkeypatch):
    csv = tmp_path / "opportunities.csv"
    csv.write_text("skill,title,provider,type,url,location,note\n"
                   "SQL,SQL bootcamp,Test Org,Workshop,https://example.org/sql,Brunei,free\n")
    monkeypatch.setattr(skillgap, "OPPORTUNITIES", csv)
    groups = client.get("/api/opportunities", params=[("skills", "sql"), ("skills", "power bi")]).json()["groups"]
    sql, bi = groups
    assert sql["has_curated"] and sql["items"][0]["title"] == "SQL bootcamp" and sql["items"][0]["curated"]
    assert not bi["has_curated"] and all(not i["curated"] for i in bi["items"])
    assert "power+bi" in bi["items"][0]["url"]
    # every skill, curated or not, also gets a Udemy course search
    for group, q in ((sql, "sql"), (bi, "power+bi")):
        udemy = [i for i in group["items"] if i["provider"] == "Udemy"]
        assert len(udemy) == 1 and udemy[0]["url"] == f"https://www.udemy.com/courses/search/?q={q}"
        assert udemy[0]["location"] == "Online" and not udemy[0]["curated"]
    assert client.get("/api/opportunities").status_code == 422


def test_meta_seeded_from_pipeline(client):
    meta = client.get("/api/meta").json()
    assert meta["counts"]["jobs"] == 6
    assert meta["counts"]["judgments"] > 0
    assert {t["name"] for t in meta["techniques"]} == {"enriched", "keywords", "binary"}
    assert "python" in meta["popular_skills"]


def test_family_skills_for_students_who_do_not_know_their_career_skills(client, monkeypatch):
    d = client.get("/api/family-skills", params={"family": "Computer and Mathematical"}).json()
    assert d["family"] == "Computer and Mathematical"
    assert d["postings"] > 0 and d["distinct_skills"] >= len(d["skills"]) > 0
    counts = [s["postings"] for s in d["skills"]]
    assert counts == sorted(counts, reverse=True) and counts[0] <= d["postings"]
    assert len(client.get("/api/family-skills", params={"family": "Computer and Mathematical", "top_n": 2}).json()["skills"]) <= 2
    assert client.get("/api/family-skills", params={"family": "No such career"}).status_code == 404
    assert client.get("/api/family-skills").status_code == 422
    # open to students when the project tools are locked
    monkeypatch.setenv("SKILLUP_ADMIN_PASSWORD", "secret")
    assert client.get("/api/family-skills", params={"family": "Computer and Mathematical"}).status_code == 200


def test_graduate_entry_recommend_and_history(client):
    g = client.post("/api/graduates", json=GRAD).json()
    assert g["skills"] == "python, sql, quantum knitting"   # normalised

    out = client.post("/api/recommend", json={"skills": g["skills"], "graduate_id": g["id"]}).json()
    assert out["results"][0]["title"] == "Data Analyst"
    assert out["unknown_skills"][0]["skill"] == "quantum knitting"
    top = out["results"][0]
    assert sum(c["contribution"] for c in top["contributions"]) == pytest.approx(top["score"], abs=1e-3)
    assert {"tableau", "excel"} <= {s["skill"] for s in out["skill_gap"]}

    detail = client.get(f"/api/graduates/{g['id']}").json()
    assert len(detail["history"]) == 1 and detail["history"][0]["id"] == out["run_id"]

    dash = client.get("/api/dashboard").json()
    assert dash["counts"]["graduates"] == 1 and dash["counts"]["recommendations"] == 1
    assert "tableau" in {s["skill"] for s in dash["cohort_skill_gaps"]}
    assert dash["programmes"] == [{"programme": "BSc Data Analytics", "graduates": 1}]


def test_graduate_edit_validation_and_delete(client):
    assert client.post("/api/graduates", json={**GRAD, "skills": "   "}).status_code == 422
    assert client.post("/api/graduates", json={**GRAD, "name": ""}).status_code == 422
    g = client.post("/api/graduates", json=GRAD).json()
    edited = client.put(f"/api/graduates/{g['id']}", json={**GRAD, "skills": "Excel, SAP"}).json()
    assert edited["skills"] == "excel, sap"
    client.post("/api/recommend", json={"skills": "excel", "graduate_id": g["id"]})
    assert client.delete(f"/api/graduates/{g['id']}").status_code == 204
    assert client.get(f"/api/graduates/{g['id']}").status_code == 404
    assert client.get("/api/dashboard").json()["counts"]["recommendations"] == 0   # cascade


def test_recommend_rejects_bad_input(client):
    assert client.post("/api/recommend", json={"skills": "python", "technique": "magic"}).status_code == 400
    assert client.post("/api/recommend", json={"skills": "python", "graduate_id": 999}).status_code == 404
    assert client.post("/api/recommend", json={"skills": "python", "top_n": 0}).status_code == 422


def test_admin_job_entry_refits_model(client):
    job = {"title": "Junior Data Scientist", "company": "Brunei Analytics", "location": "Brunei",
           "onet_family": "Computer and Mathematical", "keywords": "R, Statistics, LinkedIn",
           "description": "**Requirements**\nExperience with machine learning and Tableau."}
    preview = client.post("/api/jobs/preview", json=job).json()
    assert "linkedin" not in preview["skills_keywords"]                 # noise tag removed

    assert "data scientist" not in str(client.post(
        "/api/recommend", json={"skills": "statistics"}).json()["results"]).lower()
    created = client.post("/api/jobs", json=job).json()
    assert created["source"] == "admin"
    out = client.post("/api/recommend", json={"skills": "statistics"}).json()
    assert out["results"][0]["title"] == "Junior Data Scientist"        # model refitted

    listing = client.get("/api/jobs?source=admin").json()
    assert listing["total"] == 1
    assert client.delete("/api/jobs/0").status_code == 404              # dataset rows protected
    assert client.delete(f"/api/jobs/{created['id']}").status_code == 204
    assert client.post("/api/recommend", json={"skills": "statistics"}).json()["results"] == []


def test_job_without_skills_rejected(client):
    r = client.post("/api/jobs", json={"title": "Mystery role", "keywords": "", "description": "Nothing here."})
    assert r.status_code == 422


def test_labelling_drives_evaluation(client):
    d = client.get("/api/judgments").json()
    assert {p["profile_id"] for p in d["profiles"]} == {"P01", "P02"}
    assert client.get("/api/evaluation?k=3").json()["proxy"] is True

    for item in d["items"]:
        r = client.put(f"/api/judgments/{item['profile_id']}/{item['job_id']}", json={"relevant": 1})
        assert r.status_code == 200
    ev = client.get("/api/evaluation?k=3").json()
    assert ev["proxy"] is False and ev["labelled"] == ev["total"]
    assert all(0 <= s["precision@3"] <= 1 for s in ev["summary"])
    assert ev["preprocessing"][0]["step"] == "Load raw dataset"

    assert client.get("/api/judgments?status=unlabelled").json()["items"] == []
    assert client.put("/api/judgments/P01/99999", json={"relevant": 1}).status_code == 404
    assert client.put(f"/api/judgments/P01/{d['items'][0]['job_id']}", json={"relevant": 5}).status_code == 422

    exported = client.post("/api/judgments/export").json()
    saved = pd.read_csv(exported["path"])
    assert len(saved) == exported["rows"] and (saved["relevant"] == 1).all()


def test_public_mode_locks_admin_and_other_profiles(client, monkeypatch):
    monkeypatch.setenv("SKILLUP_ADMIN_PASSWORD", "s3cret")
    admin = ("admin", "s3cret")

    # students: plan page and its API work without a login
    assert client.get("/").status_code == 200
    assert client.get("/api/meta").status_code == 200

    # a public visitor's plan and runs are not written to the server
    guest = client.post("/api/graduates", json=GRAD).json()
    assert guest["id"] is None and guest["stored"] is False
    assert client.post("/api/recommend", json={"skills": "python"}).json()["run_id"] is None

    # a signed-in student's profile is kept, and only that student (or the admin) can open it
    assert login_as(client, monkeypatch, "mei").status_code == 200
    mine = client.post("/api/graduates", json=GRAD).json()
    assert client.post("/api/recommend", json={"skills": "python", "graduate_id": mine["id"]}).status_code == 200
    assert len(client.get(f"/api/graduates/{mine['id']}").json()["history"]) == 1
    assert client.put(f"/api/graduates/{mine['id']}", json=GRAD).status_code == 200
    client.post("/api/auth/logout")
    assert client.get(f"/api/graduates/{mine['id']}").status_code == 404          # anonymous: not theirs
    assert login_as(client, monkeypatch, "hafiz").status_code == 200
    assert client.get(f"/api/graduates/{mine['id']}").status_code == 404          # someone else's
    assert client.post("/api/recommend", json={"skills": "python", "graduate_id": mine["id"]}).status_code == 404
    client.post("/api/auth/logout")

    # project tools need the password
    page = client.get("/dashboard")
    assert page.status_code == 401 and "Basic" in page.headers["www-authenticate"]
    api = client.get("/api/graduates")
    assert api.status_code == 401 and "www-authenticate" not in api.headers   # no popup on the plan page
    assert client.delete(f"/api/graduates/{mine['id']}").status_code == 401
    assert client.post("/api/jobs", json={"title": "x"}).status_code == 401
    assert client.get("/docs").status_code == 401
    assert client.get("/dashboard", auth=("admin", "wrong")).status_code == 401
    assert client.get("/dashboard", auth=admin).status_code == 200
    assert len(client.get("/api/graduates", auth=admin).json()) == 1
    assert client.get(f"/api/graduates/{mine['id']}", auth=admin).status_code == 200


def make_pdf(lines: list[str]) -> bytes:
    """A minimal one-page PDF with selectable text (for upload tests)."""
    body = "BT /F1 12 Tf 72 720 Td " + " 0 -16 Td ".join(f"({t}) Tj" for t in lines) + " ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(body)} >>\nstream\n{body}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{obj}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return out


def upload(client, filename, data, **kw):
    return client.post("/api/cv/extract", params={"filename": filename}, content=data,
                       headers={"Content-Type": "application/octet-stream"}, **kw)


def test_cv_upload_pdf_docx_txt(client):
    pdf = upload(client, "cv.pdf", make_pdf(["Skills: Python, SQL and Tableau", "Quantum knitting club"])).json()
    assert pdf["filename"] == "cv.pdf"
    assert {"python", "sql", "tableau"} <= set(pdf["skills"])

    import io
    from docx import Document
    doc = Document()
    doc.add_paragraph("AWS Certified Cloud Practitioner, 2025")
    doc.add_table(rows=1, cols=1).rows[0].cells[0].text = "Advanced Excel"   # skills in a table
    buf = io.BytesIO()
    doc.save(buf)
    d = upload(client, "certs.docx", buf.getvalue()).json()
    assert "excel" in d["skills"] and "aws" in d["skills"]
    assert [c["name"] for c in d["certificates"]] == ["AWS Certified (any)"]
    assert "cloud computing" in d["not_in_job_postings"]   # a real skill, but no posting asks for it here

    t = upload(client, "notes.txt", "Docker – Kubernetes – Café".encode("cp1252")).json()
    assert {"docker", "kubernetes"} <= set(t["skills"])


def test_cv_upload_rejects_bad_files(client):
    assert upload(client, "photo.png", b"\x89PNG....").status_code == 422
    assert "No text" in upload(client, "scan.pdf", make_pdf([])).json()["detail"]
    assert "couldn't be opened" in upload(client, "broken.pdf", b"%PDF-1.4 garbage").json()["detail"]
    assert "couldn't be opened" in upload(client, "broken.docx", b"not a zip").json()["detail"]
    assert upload(client, "big.txt", b"x" * (5 * 1024 * 1024 + 1)).status_code == 413
    assert client.post("/api/cv/extract", content=b"python").status_code == 422   # filename required


def test_cv_upload_open_to_students_in_public_mode(client, monkeypatch):
    monkeypatch.setenv("SKILLUP_ADMIN_PASSWORD", "s3cret")
    r = upload(client, "cv.txt", b"python and sql")
    assert r.status_code == 200 and {"python", "sql"} <= set(r.json()["skills"])


def login_as(client, monkeypatch, who):
    """Sign in as a fake Google user (Google's server is stubbed out)."""
    claims = {"sub": f"sub-{who}", "email": f"{who}@example.com", "name": f"{who.title()} Tan", "picture": ""}
    monkeypatch.setattr(auth, "verify_google_token", lambda credential: claims)
    return client.post("/api/auth/google", json={"credential": "x" * 40})


def test_session_cookie_signing(monkeypatch):
    monkeypatch.setenv("SKILLUP_SESSION_SECRET", "unit-test-secret")
    token = auth.sign_session(7)
    assert auth.read_session(token) == 7
    assert auth.read_session(token[:-2] + "xx") is None                    # tampered
    assert auth.read_session("7.abc") is None and auth.read_session(None) is None
    assert auth.read_session(token, now=time.time() + 31 * 86400) is None  # expired
    monkeypatch.setenv("SKILLUP_SESSION_SECRET", "another-secret")
    assert auth.read_session(token) is None                                # different secret


def test_google_token_checks(monkeypatch):
    from google.oauth2 import id_token
    monkeypatch.delenv("GOOGLE_CLIENT_ID", raising=False)
    with pytest.raises(auth.AuthError, match="isn't set up"):
        auth.verify_google_token("tok")

    monkeypatch.setenv("GOOGLE_CLIENT_ID", "abc.apps.googleusercontent.com")
    good = {"iss": "https://accounts.google.com", "sub": "1", "email": "a@b.com",
            "email_verified": True, "name": "A B", "picture": "p"}
    seen = {}

    def accept(token, request, audience, **kw):
        seen["audience"] = audience
        return dict(good)

    monkeypatch.setattr(id_token, "verify_oauth2_token", accept)
    who = auth.verify_google_token("tok")
    assert who == {"sub": "1", "email": "a@b.com", "name": "A B", "picture": "p"}
    assert seen["audience"] == "abc.apps.googleusercontent.com"          # token must be for this site

    for bad in ({**good, "iss": "evil.example.com"}, {**good, "email_verified": False}):
        monkeypatch.setattr(id_token, "verify_oauth2_token", lambda *a, _b=bad, **k: _b)
        with pytest.raises(auth.AuthError):
            auth.verify_google_token("tok")

    def reject(*a, **k):
        raise ValueError("Token expired")
    monkeypatch.setattr(id_token, "verify_oauth2_token", reject)
    with pytest.raises(auth.AuthError, match="couldn't be verified"):
        auth.verify_google_token("tok")


def test_signin_config_and_off_switch(client, monkeypatch):
    monkeypatch.delenv("GOOGLE_CLIENT_ID", raising=False)
    assert client.get("/api/auth/config").json() == {"google_client_id": None, "password_login": True}
    r = client.post("/api/auth/google", json={"credential": "x" * 40})
    assert r.status_code == 401 and "isn't set up" in r.json()["detail"]
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "abc.apps.googleusercontent.com")
    assert client.get("/api/auth/config").json() == {"google_client_id": "abc.apps.googleusercontent.com",
                                                      "password_login": True}
    assert client.post("/api/auth/google", json={"credential": "short"}).status_code == 422


def test_login_cookie_and_logout(client, monkeypatch):
    assert client.get("/api/auth/me").json() == {"user": None}
    r = login_as(client, monkeypatch, "aisyah")
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie
    user = r.json()["user"]
    assert user["name"] == "Aisyah Tan" and set(user) == {"id", "name", "email", "picture"}   # no Google id leaked
    assert client.get("/api/auth/me").json()["user"]["email"] == "aisyah@example.com"
    assert login_as(client, monkeypatch, "aisyah").json()["user"]["id"] == user["id"]   # same account again

    client.post("/api/auth/logout")
    assert client.get("/api/auth/me").json() == {"user": None}
    client.cookies.set("skillup_session", "1.forged")                                     # forged cookie
    assert client.get("/api/auth/me").json() == {"user": None}


SIGNUP = {"name": "Aisyah Tan", "email": "Aisyah@Example.com", "password": "correct horse"}


def test_password_hashing():
    h = auth.hash_password("correct horse")
    assert h.startswith("scrypt$") and "correct" not in h
    assert auth.hash_password("correct horse") != h                # fresh salt each time
    assert auth.verify_password("correct horse", h)
    assert not auth.verify_password("wrong", h)
    assert not auth.verify_password("anything", None) and not auth.verify_password("x", "garbage")
    with pytest.raises(auth.AuthError):
        auth.check_password_rules("short")
    with pytest.raises(auth.AuthError):
        auth.clean_email("not-an-email")
    assert auth.clean_email("  A@B.com ") == "a@b.com"


def test_signup_and_login_with_email(client, monkeypatch):
    monkeypatch.setenv("SKILLUP_ADMIN_PASSWORD", "s3cret")          # public mode: students need no admin login
    r = client.post("/api/auth/signup", json=SIGNUP)
    assert r.status_code == 201
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie
    user = r.json()["user"]
    assert user["email"] == "aisyah@example.com" and set(user) == {"id", "name", "email", "picture"}
    assert client.get("/api/auth/me").json()["user"]["id"] == user["id"]

    client.post("/api/auth/logout")
    assert client.get("/api/auth/me").json() == {"user": None}
    r = client.post("/api/auth/login", json={"email": "AISYAH@example.com", "password": "correct horse"})
    assert r.status_code == 200 and r.json()["user"]["id"] == user["id"]
    assert client.get("/api/auth/me").json()["user"]["id"] == user["id"]

    # the plan is saved to this account like a Google one
    g = client.post("/api/graduates", json=GRAD).json()
    assert client.get("/api/me/profile").json()["profile"]["id"] == g["id"]


def test_signup_and_login_errors(client):
    assert client.post("/api/auth/signup", json={**SIGNUP, "password": "short"}).status_code == 422
    assert client.post("/api/auth/signup", json={**SIGNUP, "email": "nope"}).status_code == 422
    assert client.post("/api/auth/signup", json={**SIGNUP, "name": "   "}).status_code == 422
    assert client.post("/api/auth/signup", json=SIGNUP).status_code == 201
    dup = client.post("/api/auth/signup", json={**SIGNUP, "name": "Someone Else", "password": "another pass"})
    assert dup.status_code == 409 and "Log in instead" in dup.json()["detail"]
    client.post("/api/auth/logout")

    wrong = client.post("/api/auth/login", json={"email": SIGNUP["email"], "password": "not it"})
    unknown = client.post("/api/auth/login", json={"email": "nobody@example.com", "password": "not it"})
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()                             # doesn't reveal which emails exist
    assert client.get("/api/auth/me").json() == {"user": None}


def test_login_is_throttled_after_repeated_failures(client, monkeypatch):
    monkeypatch.setattr(auth, "throttle", auth.LoginThrottle(limit=3, window=600))
    client.post("/api/auth/signup", json=SIGNUP)
    client.post("/api/auth/logout")
    bad = {"email": SIGNUP["email"], "password": "not it"}
    assert [client.post("/api/auth/login", json=bad).status_code for _ in range(3)] == [401, 401, 401]
    assert client.post("/api/auth/login", json=bad).status_code == 429
    good = {"email": SIGNUP["email"], "password": SIGNUP["password"]}
    assert client.post("/api/auth/login", json=good).status_code == 429   # blocked until the window passes


def test_throttle_window():
    t = auth.LoginThrottle(limit=2, window=100)
    t.fail("k", now=0); t.fail("k", now=10)
    assert t.blocked("k", now=20) and not t.blocked("other", now=20)
    assert not t.blocked("k", now=200)                                    # old failures expire
    t.fail("k", now=300); t.clear("k")
    assert not t.blocked("k", now=301)


def test_home_page_is_public_and_plan_moved(client, monkeypatch):
    monkeypatch.setenv("SKILLUP_ADMIN_PASSWORD", "s3cret")
    home, plan = client.get("/"), client.get("/plan")
    assert home.status_code == plan.status_code == 200
    assert "Make my skill plan" in home.text and "Make my skill plan" not in plan.text
    assert "id=\"form\"" in plan.text and "id=\"form\"" not in home.text


def test_login_saves_plan_to_account_and_keeps_it_private(client, monkeypatch):
    monkeypatch.setenv("SKILLUP_ADMIN_PASSWORD", "s3cret")      # public mode: ownership is enforced
    assert client.get("/login").status_code == 200              # login page is open to students
    assert client.get("/api/me/profile").status_code == 401
    login_as(client, monkeypatch, "aisyah")
    assert client.get("/api/me/profile").json() == {"profile": None}

    g = client.post("/api/graduates", json=GRAD).json()
    again = client.post("/api/graduates", json={**GRAD, "skills": "Excel, SAP"}).json()
    assert again["id"] == g["id"] and again["skills"] == "excel, sap"     # one plan profile per account

    # the account itself opens it, no browser key needed
    assert client.post("/api/recommend", json={"skills": "excel", "graduate_id": g["id"]}).status_code == 200
    profile = client.get("/api/me/profile").json()["profile"]
    assert profile["id"] == g["id"] and len(profile["history"]) == 1
    assert client.get(f"/api/graduates/{g['id']}").status_code == 200

    client.cookies.clear()                                      # not signed in
    assert client.get(f"/api/graduates/{g['id']}").status_code == 404
    login_as(client, monkeypatch, "hafiz")                      # a different student
    assert client.get(f"/api/graduates/{g['id']}").status_code == 404
    assert client.put(f"/api/graduates/{g['id']}", json=GRAD).status_code == 404
    assert client.post("/api/recommend", json={"skills": "excel", "graduate_id": g["id"]}).status_code == 404
    assert client.get("/api/me/profile").json() == {"profile": None}


def test_delete_account_removes_plan_and_history(client, monkeypatch):
    login_as(client, monkeypatch, "aisyah")
    g = client.post("/api/graduates", json=GRAD).json()
    client.post("/api/recommend", json={"skills": "python", "graduate_id": g["id"]})
    assert client.delete("/api/auth/account").status_code == 204
    assert client.get("/api/auth/me").json() == {"user": None}
    assert client.get(f"/api/graduates/{g['id']}").status_code == 404
    assert client.get("/api/dashboard").json()["counts"]["recommendations"] == 0
    assert client.delete("/api/auth/account").status_code == 401        # no longer signed in


def test_insights_endpoints(client):
    d = client.get("/api/insights/demand?column=skills_keywords").json()
    assert d["postings"] == 6
    assert d["top_skills"][0]["postings"] >= d["top_skills"][-1]["postings"]
    fam = client.get("/api/insights/demand?families=Business%20and%20Financial%20Operations").json()
    assert fam["postings"] == 2
    assert client.get("/api/insights/heatmap").json()
    s = client.get("/api/insights/skill?skill=excel&column=skills_keywords").json()
    assert s["postings"] == 3
    assert client.get("/api/insights/skill?skill=nope").status_code == 404
    assert client.get("/api/insights/demand?column=bad").status_code == 400


def test_public_visitors_keep_nothing_on_the_server(client, monkeypatch):
    """Without sign-in on a public site, a plan and its runs are not written to the database."""
    monkeypatch.delenv("SKILLUP_ADMIN_EMAIL", raising=False)
    monkeypatch.setenv("SKILLUP_ADMIN_PASSWORD", "s3cret")
    r = client.post("/api/graduates", json=GRAD)
    assert r.status_code == 201 and r.json()["id"] is None and r.json()["stored"] is False
    rec = client.post("/api/recommend", json={"skills": "python, sql", "technique": "enriched",
                                              "top_n": 5, "families": [], "graduate_id": None})
    assert rec.status_code == 200 and rec.json()["run_id"] is None and rec.json()["results"]
    assert client.get("/api/graduates", auth=("admin", "s3cret")).json() == []


def test_signed_in_student_and_admin_records_are_kept(client, monkeypatch):
    monkeypatch.delenv("SKILLUP_ADMIN_EMAIL", raising=False)
    monkeypatch.setenv("SKILLUP_ADMIN_PASSWORD", "s3cret")
    assert login_as(client, monkeypatch, "aisyah").status_code == 200
    g = client.post("/api/graduates", json=GRAD)
    assert g.status_code == 201 and g.json()["id"] is not None
    rec = client.post("/api/recommend", json={"skills": "python, sql", "technique": "enriched",
                                              "top_n": 5, "families": [], "graduate_id": None})
    assert rec.json()["run_id"] is not None
    assert len(client.get("/api/graduates", auth=("admin", "s3cret")).json()) == 1
    client.post("/api/auth/logout")
    admin = {"Authorization": "Basic " + base64.b64encode(b"admin:s3cret").decode()}
    rec2 = client.post("/api/recommend", headers=admin, json={"skills": "python", "technique": "enriched",
                                                               "top_n": 5, "families": [], "graduate_id": None})
    assert rec2.json()["run_id"] is not None
