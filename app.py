"""Flask app: auth, RBAC, document ingestion, cited Q&A, audit + feedback."""
import functools
import logging
import os
import re
import secrets
import sqlite3
import tempfile
import time
from datetime import timedelta

from flask import Flask, abort, g, jsonify, redirect, render_template, request, session, url_for
from markupsafe import escape
from werkzeug.exceptions import HTTPException
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

import config
import db
import llm
import rag

FALLBACK_MESSAGE = "Not enough evidence in uploaded documents to answer this question."
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
WORKSPACE_RE = re.compile(r"^[a-z0-9][a-z0-9 _.-]{1,49}$")
ROLES = ("admin", "viewer")


def create_app():
    app = Flask(__name__)
    secret = config.SECRET_KEY
    if not secret:
        logging.warning("SECRET_KEY is not set; using an insecure development key.")
        secret = "dev-only-insecure-key"
    app.config.update(
        SECRET_KEY=secret,
        MAX_CONTENT_LENGTH=config.MAX_UPLOAD_MB * 1024 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=config.SESSION_COOKIE_SECURE,
        PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
    )
    logging.basicConfig(level=logging.INFO)
    db.init_app(app)
    db.init_db()
    rag.warm_up()

    # ------------------------------------------------------------------ helpers
    def get_db():
        return db.get_db()

    def current_user():
        if "user" in g:
            return g.user
        user_id = session.get("user_id")
        g.user = None
        if user_id is not None:
            g.user = db.query_one(
                get_db(),
                "SELECT u.id, u.workspace_id, u.username, u.role, w.name AS workspace_name "
                "FROM users u JOIN workspaces w ON w.id = u.workspace_id WHERE u.id = ?",
                (user_id,),
            )
            if g.user is None:
                session.clear()
        return g.user

    def is_api_request():
        return request.path.startswith("/api/")

    def login_required(view):
        @functools.wraps(view)
        def wrapped(*args, **kwargs):
            if current_user() is None:
                if is_api_request():
                    return jsonify(error="Authentication required."), 401
                return redirect(url_for("login"))
            return view(*args, **kwargs)

        return wrapped

    def role_required(*roles):
        def decorator(view):
            @functools.wraps(view)
            def wrapped(*args, **kwargs):
                if current_user()["role"] not in roles:
                    if is_api_request():
                        return jsonify(error="You do not have permission to do that."), 403
                    abort(403, "You do not have permission to view this page.")
                return view(*args, **kwargs)

            return login_required(wrapped)

        return decorator

    def start_session(user_id):
        session.clear()  # prevents session fixation
        session.permanent = True
        session["user_id"] = user_id
        session["csrf_token"] = secrets.token_urlsafe(32)

    def auth_error(message, status, mode):
        if request.is_json:
            return jsonify(error=message), status
        return render_template("login.html", error=message, mode=mode), status

    def request_data():
        if request.is_json:
            return request.get_json(silent=True) or {}
        return request.form

    # ---------------------------------------------------------------- hooks
    @app.before_request
    def csrf_protect():
        if "csrf_token" not in session:
            session["csrf_token"] = secrets.token_urlsafe(32)
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            sent = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token") or ""
            if not secrets.compare_digest(sent, session["csrf_token"]):
                abort(400, "CSRF token missing or invalid.")

    @app.after_request
    def security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'"
        return response

    @app.context_processor
    def inject_globals():
        return {"csrf_token": session.get("csrf_token", ""), "user": current_user()}

    # ---------------------------------------------------------------- pages / auth
    @app.get("/")
    def index():
        return redirect(url_for("dashboard" if current_user() else "login"))

    @app.get("/api/csrf")
    def csrf_token_endpoint():
        return jsonify(csrf_token=session["csrf_token"])

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "GET":
            if current_user():
                return redirect(url_for("dashboard"))
            return render_template("login.html", error=None, mode="login")
        data = request_data()
        username = (data.get("username") or "").strip()
        password = data.get("password") or ""
        row = db.query_one(get_db(), "SELECT id, password_hash FROM users WHERE username = ?", (username,))
        if row is None or not check_password_hash(row["password_hash"], password):
            return auth_error("Invalid username or password.", 401, "login")
        start_session(row["id"])
        if request.is_json:
            return jsonify(ok=True, csrf_token=session["csrf_token"])
        return redirect(url_for("dashboard"))

    @app.post("/register")
    def register():
        data = request_data()
        username = (data.get("username") or "").strip()
        password = data.get("password") or ""
        workspace = re.sub(r"\s+", " ", (data.get("workspace") or "").strip()).lower()
        if not USERNAME_RE.match(username):
            return auth_error("Username must be 3-32 characters: letters, digits, . _ -", 400, "register")
        if len(password) < 8:
            return auth_error("Password must be at least 8 characters.", 400, "register")
        if not WORKSPACE_RE.match(workspace):
            return auth_error("Workspace name must be 2-50 characters (letters, digits, spaces, . _ -).", 400, "register")

        conn = get_db()
        role = "viewer"
        row = db.query_one(conn, "SELECT id FROM workspaces WHERE name = ?", (workspace,))
        if row is None:
            try:
                workspace_id = db.execute(conn, "INSERT INTO workspaces (name) VALUES (?)", (workspace,))
                role = "admin"  # first user of a brand-new workspace
            except sqlite3.IntegrityError:  # lost a race with another registration
                workspace_id = db.query_one(conn, "SELECT id FROM workspaces WHERE name = ?", (workspace,))["id"]
        else:
            workspace_id = row["id"]
        try:
            user_id = db.execute(
                conn,
                "INSERT INTO users (workspace_id, username, password_hash, role) VALUES (?, ?, ?, ?)",
                (workspace_id, username, generate_password_hash(password), role),
            )
        except sqlite3.IntegrityError:
            return auth_error("That username is already taken.", 409, "register")
        start_session(user_id)
        if request.is_json:
            return jsonify(ok=True, role=role, csrf_token=session["csrf_token"]), 201
        return redirect(url_for("dashboard"))

    @app.post("/logout")
    def logout():
        session.clear()
        if request.is_json:
            return jsonify(ok=True)
        return redirect(url_for("login"))

    @app.get("/dashboard")
    @login_required
    def dashboard():
        return render_template("dashboard.html")

    @app.get("/admin")
    @role_required("admin")
    def admin():
        return render_template("admin.html")

    # ---------------------------------------------------------------- documents
    @app.get("/api/documents")
    @login_required
    def list_documents():
        rows = db.query_all(
            get_db(),
            "SELECT id, filename, file_size, status, error_message, chunk_count, created_at "
            "FROM documents WHERE workspace_id = ? ORDER BY id DESC",
            (current_user()["workspace_id"],),
        )
        return jsonify(documents=[dict(r) for r in rows])

    @app.post("/api/documents")
    @role_required("admin")
    def upload_document():
        file = request.files.get("file")
        if file is None or not file.filename:
            return jsonify(error="No file provided."), 400
        filename = secure_filename(file.filename)
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        if ext not in config.ALLOWED_EXTENSIONS:
            return jsonify(error="Only .pdf, .txt and .md files are allowed."), 400

        user, conn = current_user(), get_db()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, f"upload.{ext}")
            file.save(path)
            size = os.path.getsize(path)
            if size == 0:
                return jsonify(error="The uploaded file is empty."), 400
            doc_id = db.execute(
                conn,
                "INSERT INTO documents (workspace_id, filename, file_size, status, uploaded_by) "
                "VALUES (?, ?, ?, 'processing', ?)",
                (user["workspace_id"], filename, size, user["id"]),
            )
            rag.ingest_document(conn, doc_id, user["workspace_id"], path, ext)
        doc = db.query_one(
            conn,
            "SELECT id, filename, file_size, status, error_message, chunk_count, created_at "
            "FROM documents WHERE id = ?",
            (doc_id,),
        )
        if doc["status"] != "ready":
            return jsonify(error=f"Ingestion failed: {doc['error_message']}", document=dict(doc)), 422
        return jsonify(document=dict(doc)), 201

    @app.delete("/api/documents/<int:document_id>")
    @role_required("admin")
    def delete_document(document_id):
        conn = get_db()
        row = db.query_one(
            conn,
            "SELECT id FROM documents WHERE id = ? AND workspace_id = ?",
            (document_id, current_user()["workspace_id"]),
        )
        if row is None:
            return jsonify(error="Document not found."), 404
        db.execute(conn, "DELETE FROM documents WHERE id = ?", (document_id,))  # chunks cascade
        return jsonify(ok=True)

    # ---------------------------------------------------------------- users
    @app.get("/api/users")
    @role_required("admin")
    def list_users():
        rows = db.query_all(
            get_db(),
            "SELECT id, username, role, created_at FROM users WHERE workspace_id = ? ORDER BY id",
            (current_user()["workspace_id"],),
        )
        return jsonify(users=[dict(r) for r in rows], me=current_user()["id"])

    @app.patch("/api/users/<int:user_id>/role")
    @role_required("admin")
    def change_role(user_id):
        role = (request.get_json(silent=True) or {}).get("role")
        if role not in ROLES:
            return jsonify(error="Role must be 'admin' or 'viewer'."), 400
        conn, workspace_id = get_db(), current_user()["workspace_id"]
        target = db.query_one(
            conn, "SELECT id, role FROM users WHERE id = ? AND workspace_id = ?", (user_id, workspace_id)
        )
        if target is None:
            return jsonify(error="User not found."), 404
        if target["role"] == "admin" and role == "viewer":
            admins = db.query_one(
                conn, "SELECT COUNT(*) AS n FROM users WHERE workspace_id = ? AND role = 'admin'", (workspace_id,)
            )["n"]
            if admins <= 1:
                return jsonify(error="A workspace must keep at least one admin."), 400
        db.execute(conn, "UPDATE users SET role = ? WHERE id = ?", (role, user_id))
        return jsonify(ok=True, role=role)

    # ---------------------------------------------------------------- Q&A
    @app.post("/api/ask")
    @login_required
    def ask():
        question = ((request.get_json(silent=True) or {}).get("question") or "").strip()
        if not question:
            return jsonify(error="Please enter a question."), 400
        if len(question) > config.MAX_QUESTION_CHARS:
            return jsonify(error=f"Question must be at most {config.MAX_QUESTION_CHARS} characters."), 400

        user, conn = current_user(), get_db()
        started = time.perf_counter()
        hits = rag.retrieve(conn, user["workspace_id"], question, config.TOP_K)
        top_score = hits[0]["score"] if hits else 0.0
        low_confidence = top_score < config.SIMILARITY_THRESHOLD
        if low_confidence:
            answer, mode, citations = FALLBACK_MESSAGE, "fallback", []
        else:
            grounded = [h for h in hits if h["score"] >= config.SIMILARITY_THRESHOLD]
            answer, mode = llm.generate_answer(question, grounded)
            citations = llm.unique_citations(grounded)
        latency_ms = round((time.perf_counter() - started) * 1000, 1)

        query_id = db.execute(
            conn,
            "INSERT INTO queries (user_id, workspace_id, question, answer, top_score, latency_ms, low_confidence) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (user["id"], user["workspace_id"], question, answer, top_score, latency_ms, int(low_confidence)),
        )
        return jsonify(
            query_id=query_id,
            answer=answer,
            mode=mode,
            citations=citations,
            low_confidence=low_confidence,
            top_score=top_score,
            latency_ms=latency_ms,
            sources=[
                {
                    "filename": h["filename"],
                    "page_number": h["page_number"],
                    "chunk_index": h["chunk_index"],
                    "score": h["score"],
                    "snippet": h["content"][:300],
                }
                for h in hits
            ],
        )

    @app.post("/api/feedback")
    @login_required
    def feedback():
        data = request.get_json(silent=True) or {}
        rating = data.get("rating")
        query_id = data.get("query_id")
        if rating not in (1, -1) or not isinstance(query_id, int):
            return jsonify(error="Provide an integer query_id and rating of 1 or -1."), 400
        user, conn = current_user(), get_db()
        owned = db.query_one(
            conn,
            "SELECT id FROM queries WHERE id = ? AND user_id = ? AND workspace_id = ?",
            (query_id, user["id"], user["workspace_id"]),
        )
        if owned is None:
            return jsonify(error="Query not found."), 404
        existing = db.query_one(
            conn, "SELECT id FROM feedback WHERE query_id = ? AND user_id = ?", (query_id, user["id"])
        )
        if existing:
            db.execute(conn, "UPDATE feedback SET rating = ? WHERE id = ?", (rating, existing["id"]))
        else:
            db.execute(
                conn, "INSERT INTO feedback (query_id, user_id, rating) VALUES (?, ?, ?)", (query_id, user["id"], rating)
            )
        return jsonify(ok=True)

    # ---------------------------------------------------------------- audit
    @app.get("/api/audit")
    @role_required("admin")
    def audit():
        conn, workspace_id = get_db(), current_user()["workspace_id"]
        stats = db.query_one(
            conn,
            "SELECT COUNT(*) AS total_queries, COALESCE(AVG(latency_ms), 0) AS avg_latency_ms, "
            "COALESCE(SUM(low_confidence), 0) AS low_confidence_count FROM queries WHERE workspace_id = ?",
            (workspace_id,),
        )
        fb = db.query_one(
            conn,
            "SELECT COALESCE(SUM(CASE WHEN f.rating = 1 THEN 1 ELSE 0 END), 0) AS thumbs_up, "
            "COALESCE(SUM(CASE WHEN f.rating = -1 THEN 1 ELSE 0 END), 0) AS thumbs_down "
            "FROM feedback f JOIN queries q ON q.id = f.query_id WHERE q.workspace_id = ?",
            (workspace_id,),
        )
        recent = db.query_all(
            conn,
            "SELECT q.id, u.username, q.question, q.answer, q.top_score, q.latency_ms, q.low_confidence, "
            "q.created_at, (SELECT f.rating FROM feedback f WHERE f.query_id = q.id ORDER BY f.id DESC LIMIT 1) AS rating "
            "FROM queries q JOIN users u ON u.id = q.user_id WHERE q.workspace_id = ? ORDER BY q.id DESC LIMIT 25",
            (workspace_id,),
        )
        return jsonify(
            total_queries=stats["total_queries"],
            avg_latency_ms=round(stats["avg_latency_ms"], 1),
            low_confidence_count=stats["low_confidence_count"],
            thumbs_up=fb["thumbs_up"],
            thumbs_down=fb["thumbs_down"],
            recent=[dict(r) for r in recent],
        )

    @app.get("/api/health")
    def health():
        try:
            db.query_one(get_db(), "SELECT 1")
            db_ok = True
        except Exception:  # noqa: BLE001
            db_ok = False
        llm_active = (
            config.LLM_PROVIDER
            if (config.LLM_PROVIDER == "gemini" and config.GEMINI_API_KEY)
            or (config.LLM_PROVIDER == "openai" and config.OPENAI_API_KEY)
            else "extractive"
        )
        return jsonify(status="ok" if db_ok else "degraded", database=db_ok,
                       embedding_backend=config.EMBEDDING_BACKEND, llm_mode=llm_active), (200 if db_ok else 503)

    # ---------------------------------------------------------------- errors
    def error_response(code, message):
        if is_api_request():
            return jsonify(error=message), code
        return f"<h1>{code}</h1><p>{escape(message)}</p><p><a href='/'>Back to the app</a></p>", code

    @app.errorhandler(HTTPException)
    def handle_http_error(exc):
        if exc.code == 413:
            return error_response(413, f"File too large (limit {config.MAX_UPLOAD_MB} MB).")
        return error_response(exc.code, exc.description)

    @app.errorhandler(Exception)
    def handle_unexpected_error(exc):
        logging.exception("Unhandled error: %s", exc)
        return error_response(500, "Internal server error.")

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=os.environ.get("FLASK_DEBUG") == "1")
