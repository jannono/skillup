@echo off
title SkillUp server (close this window to stop the website)
cd /d "%~dp0"
rem Administrator account for the project tools (/dashboard, /jobs, ...). Sign up with this e-mail first.
rem Set this on your own laptop only; do not set it on the public Render site.
set SKILLUP_ADMIN_EMAIL=syazanabahni182@gmail.com
rem Fixed signing key so logins survive a restart of this window (keep it private).
set SKILLUP_SESSION_SECRET=QyWR0GfL3otRC1bqVN6uP4Eeu_fUE9W441woHCvDLII
start "" "http://localhost:8010/plan"
".venv\Scripts\python.exe" -m uvicorn webapp.main:app --port 8010
pause
