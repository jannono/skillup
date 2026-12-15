# SkillUp

Choose a target career, enter your skills, and see the jobs that fit you and the
skills to learn next. Recommendations use TF-IDF and cosine similarity over a
dataset of job postings.

Dataset: Techsalerator (2024), *Job Posting Data in Brunei*, Kaggle. The postings
are a proxy for the Brunei labour market.

## Run it

    pip install -r requirements.txt
    uvicorn webapp.main:app --port 8000

Then open http://localhost:8000.

## Settings (environment variables)

| Name | What it does |
|------|--------------|
| `SKILLUP_ADMIN_PASSWORD` | Locks the project tools (dashboard, job postings, labelling, evaluation). If unset, everything is open. |
| `SKILLUP_SESSION_SECRET` | Signs the login cookie. Set it so logins survive a restart. |
| `GOOGLE_CLIENT_ID` | Optional. Adds "Continue with Google" to the login page. |
| `SKILLGAP_DB` | Optional. Path of the SQLite database file. |

Accounts and saved plans live in a SQLite file. On a free host that file is erased
whenever the service restarts.
