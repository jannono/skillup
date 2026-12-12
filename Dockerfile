# SkillUp website. Runs on Render (and any other Docker host).
FROM python:3.12-slim

# Run as an ordinary user with a writable home for the database.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .

# The host tells the app which port to use through $PORT (Render sets it).
EXPOSE 10000
CMD ["sh", "-c", "uvicorn webapp.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
