# Document-Grounded Q&A Assistant (RAG) with Role-Based Access Control

Upload PDFs / text / markdown into a workspace, then ask questions. Answers are generated **only** from that
workspace's documents, include inline citations (`[filename, p. X]`), and fall back to
"Not enough evidence in uploaded documents" when retrieval confidence is below a threshold.

## Architecture

```
 Browser (HTML + CSS + vanilla JS)
        |  HTTPS / session cookie (HttpOnly, SameSite=Lax) + CSRF header
        v
 +-----------------------------  Flask app.py  -----------------------------+
 |  auth + RBAC decorators | /api/documents | /api/ask | /api/feedback | /api/audit |
 +------+---------------------+-----------------+--------------------------+
        |                     |                 |
        v                     v                 v
     db.py (SQLite)        rag.py            llm.py
  workspaces, users,   parse (pypdf/txt) ->   Gemini | OpenAI-compatible
  documents, chunks,   chunk -> embed         | extractive fallback (offline)
  queries, feedback    (MiniLM) -> cosine
                       top-K (NumPy), scoped
                       by workspace_id
```

Request flow for `/api/ask`: auth -> embed question -> load workspace chunks -> cosine top-K ->
threshold check -> (LLM or extractive) answer + citations -> audit row -> JSON.

## Folder tree

```
rag-rbac-app/
├── app.py            config.py        db.py          schema.sql
├── rag.py            llm.py           seed.py        eval.py
├── eval_set.json     requirements.txt .env.example   .gitignore
├── templates/  base.html login.html dashboard.html admin.html
├── static/     style.css app.js
├── deploy/     rag-rbac.service
├── sample_docs/ data/
```

## Local setup

```bash
python3.11 -m venv venv && source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional, smaller install
pip install -r requirements.txt
cp .env.example .env            # set SECRET_KEY:  python -c "import secrets;print(secrets.token_hex(32))"
python seed.py                  # demo workspace, admin/viewer users, sample policy
python app.py                   # http://127.0.0.1:5000
```

Demo logins: `admin / Admin@12345`, `viewer / Viewer@12345`.
The first run downloads `all-MiniLM-L6-v2` (~90 MB) once.

### Test with curl

```bash
BASE=http://127.0.0.1:5000; JAR=/tmp/cj.txt
tok() { python -c "import sys,json;print(json.load(sys.stdin)['csrf_token'])"; }

CSRF=$(curl -s -c $JAR $BASE/api/csrf | tok)
CSRF=$(curl -s -b $JAR -c $JAR -X POST $BASE/login -H "Content-Type: application/json" \
  -H "X-CSRF-Token: $CSRF" -d '{"username":"admin","password":"Admin@12345"}' | tok)

curl -s $BASE/api/health
curl -s -b $JAR -X POST $BASE/api/ask -H "Content-Type: application/json" -H "X-CSRF-Token: $CSRF" \
  -d '{"question":"How many days of paid annual leave do employees get?"}'
curl -s -b $JAR -X POST $BASE/api/documents -H "X-CSRF-Token: $CSRF" -F "file=@sample_docs/company_policy.md"
curl -s -b $JAR $BASE/api/audit
```

## Evaluation (your resume numbers)

```bash
python eval.py                       # prints Hit@1 / Hit@3 / Hit@K, MRR, avg + p95 retrieval latency
python eval.py --k 5 --workspace demo-corp
```
Results are also saved to `eval_results.json`. Tune `SIMILARITY_THRESHOLD`, `CHUNK_SIZE`, `CHUNK_OVERLAP`
and re-run to show measured improvements. Add your own PDFs and questions to `eval_set.json` for a more
credible benchmark.

## Linux deployment (Rocky Linux 9 / RHEL family; systemd + gunicorn)

```bash
sudo dnf install -y python3.11 python3.11-pip git
sudo useradd --system --create-home --shell /sbin/nologin ragapp
sudo mkdir -p /opt/rag-rbac-app && sudo chown ragapp:ragapp /opt/rag-rbac-app
# copy the project into /opt/rag-rbac-app (git clone or scp), then:
sudo -u ragapp bash -c '
  cd /opt/rag-rbac-app
  python3.11 -m venv venv && source venv/bin/activate
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  pip install -r requirements.txt
  cp .env.example .env
'
sudo -u ragapp nano /opt/rag-rbac-app/.env      # SECRET_KEY, LLM_PROVIDER + key, DATABASE_PATH=/opt/rag-rbac-app/data/app.db
sudo -u ragapp bash -c 'cd /opt/rag-rbac-app && source venv/bin/activate && HF_HOME=/opt/rag-rbac-app/.cache/huggingface python seed.py'

sudo cp /opt/rag-rbac-app/deploy/rag-rbac.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now rag-rbac
sudo systemctl status rag-rbac
journalctl -u rag-rbac -f

sudo firewall-cmd --permanent --add-port=8000/tcp
sudo firewall-cmd --reload
curl http://<server-ip>:8000/api/health
```

If systemd reports `status=203/EXEC`, SELinux is blocking the venv binary:
`sudo restorecon -Rv /opt/rag-rbac-app`. When serving over HTTPS (recommended: put nginx/Caddy in front),
set `SESSION_COOKIE_SECURE=true`. Change the seed passwords (or delete the demo users) before exposing the server.

## Design notes

- **Workspace isolation**: every chunk/document/query row carries `workspace_id`; retrieval filters on it in SQL before any scoring.
- **RBAC**: `login_required` / `role_required('admin')` decorators; the role is re-read from the DB on every request so promotions/demotions apply immediately. A workspace always keeps at least one admin.
- **Security**: werkzeug password hashing, HttpOnly + SameSite cookies, CSRF tokens, parameterized SQL only, upload extension whitelist + size cap, CSP header, `textContent` rendering in the UI.
- **Retrieval**: embeddings are L2-normalised float32 BLOBs; cosine similarity is a single NumPy matrix product.
- **Offline mode**: with no API key the extractive fallback returns the best-matching source sentences with citations.
- **Testing without the model**: `EMBEDDING_BACKEND=hashing` swaps in a deterministic bag-of-words embedder (CI/offline only; do not quote its metrics).

## Known limitations / next steps

Brute-force NumPy search is fine up to tens of thousands of chunks (move to pgvector/FAISS beyond that);
ingestion runs synchronously (move to a job queue); anyone who knows a workspace name can register as a
viewer (add invite codes); no login rate-limiting; `.md/.txt` files are treated as a single page.

## Resume bullet templates (fill from `eval.py` output only)

1. Built a document-grounded Q&A (RAG) web app with Flask, SQLite and sentence-transformers (all-MiniLM-L6-v2) that
   returns cited answers; retrieval reached **Hit@[K] = [hit_at_k]%** and **MRR [mrr]** on a **[questions]**-question eval set with
   **[avg_retrieval_latency_ms] ms** average retrieval latency.
2. Implemented role-based access control (admin/viewer), strict per-workspace data isolation, CSRF protection, hashed passwords
   and parameterized SQL; added an audit log tracking **[total_queries]** queries, **[avg_latency_ms] ms** average end-to-end latency,
   and a **[low_confidence_rate]%** low-confidence rate with user thumbs-up/down feedback.
3. Designed a PDF/TXT/MD ingestion pipeline (overlapping chunking at **[CHUNK_SIZE]/[CHUNK_OVERLAP]**, similarity-threshold guardrail
   returning a "not enough evidence" fallback, offline extractive mode) and deployed it on Linux with gunicorn + systemd behind firewalld.
