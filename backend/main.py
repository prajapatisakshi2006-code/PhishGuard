from __future__ import annotations

import hashlib
import html
import io
import json
import re
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from email import policy
from email.parser import BytesParser
from email.utils import parseaddr
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from backend import db
from backend.model import ModelRegistry, ModelUnavailable, SOURCE
from backend.url_analysis import extract_urls, inspect_url

ROOT = Path(__file__).resolve().parent.parent
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_TEXT_CHARS = 200_000
SUSPICIOUS_TERMS = (
    "verify your account", "password expires", "confirm your password", "urgent action",
    "account will be suspended", "unusual sign-in", "click here", "wire transfer",
    "gift card", "payment overdue", "update your payment", "reset your password",
    "act immediately", "confidential information", "bank details",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    app.state.models = ModelRegistry()
    yield


app = FastAPI(title="PhishGuard AI API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False,
                   allow_methods=["GET", "POST", "PATCH", "OPTIONS"], allow_headers=["*"])


class EmailInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sender: str = Field(default="", max_length=320)
    recipient: str = Field(default="", max_length=320)
    subject: str = Field(default="", max_length=998)
    body: str = Field(default="", max_length=MAX_TEXT_CHARS)

    @field_validator("sender", "recipient")
    @classmethod
    def validate_email_if_present(cls, value: str) -> str:
        value = value.strip()
        if value and ("@" not in value or re.search(r"\s", value)):
            raise ValueError("must be a valid email address")
        return value

    @field_validator("subject", "body")
    @classmethod
    def reject_null_bytes(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("must not contain null bytes")
        return value


class AssistantInput(BaseModel):
    question: str = Field(min_length=3, max_length=4000)


class InvestigationCreate(BaseModel):
    analysis_id: int
    title: str = Field(min_length=1, max_length=300)
    status: str = Field(default="Open", max_length=40)
    analyst: str = Field(default="", max_length=200)
    analyst_notes: str = Field(default="", max_length=20_000)


class InvestigationUpdate(BaseModel):
    status: str | None = Field(default=None, max_length=40)
    analyst: str | None = Field(default=None, max_length=200)
    analyst_notes: str | None = Field(default=None, max_length=20_000)
    analyst_confirmed: bool | None = None


def registry(request: Request) -> ModelRegistry:
    return request.app.state.models


def require_model(request: Request) -> ModelRegistry:
    models = registry(request)
    if not models.available:
        raise HTTPException(status_code=503, detail=models.error or "Trained model unavailable")
    return models


def dt_cutoff(value: str) -> str:
    days = {"7d": 7, "30d": 30, "90d": 90}.get(value)
    if days is None:
        raise HTTPException(status_code=422, detail="range must be one of: 7d, 30d, 90d")
    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")


def risk_severity(score: float, url_results: list[dict[str, Any]]) -> str:
    url_bump = min(0.12, sum(float(x.get("score", 0)) for x in url_results) * 0.04)
    combined = min(1.0, score + url_bump)
    if combined >= 0.90:
        return "Critical"
    if combined >= 0.70:
        return "High"
    if combined >= 0.42:
        return "Medium"
    return "Low"


def make_recommendations(verdict: str, urls: list[dict[str, Any]]) -> list[str]:
    if verdict == "Phishing Email":
        result = ["Do not reply, open attachments, or follow links in this message.",
                  "Verify the request through a known, independent contact channel.",
                  "Submit the message to your organization’s reporting process and follow incident policy."]
    elif verdict == "Needs Review":
        result = ["Have an analyst verify the sender and request through a known channel.",
                  "Do not use links or contact details supplied in the message while reviewing it."]
    else:
        result = ["No phishing indicators were strongly scored by this model; continue normal precautions.",
                  "Treat this automated prediction as triage guidance, not a guarantee of safety."]
    if any(x.get("risk") in {"medium", "high"} for x in urls):
        result.append("Review flagged URL structure in a safe analysis environment; the destination was not contacted.")
    return result


def analyze_message(request: Request, message: EmailInput) -> dict[str, Any]:
    if not message.subject.strip() and not message.body.strip():
        raise HTTPException(status_code=422, detail="Provide a subject or email body.")
    if len(message.body) > MAX_TEXT_CHARS:
        raise HTTPException(status_code=413, detail="Email body exceeds the 200,000 character limit.")
    models = require_model(request)
    content = "\n".join(x for x in (f"Subject: {message.subject.strip()}" if message.subject.strip() else "",
                                     message.body.strip()) if x)
    prediction = models.predict(content)
    p = prediction["phishing_probability"]
    model_prediction = prediction["verdict"]
    confidence = prediction["confidence"]
    verdict = model_prediction if confidence >= 0.65 else "Needs Review"
    raw_urls = extract_urls(content)
    url_results = [inspect_url(url) for url in raw_urls]
    severity = risk_severity(p, url_results)
    suspicious = [term for term in SUSPICIOUS_TERMS if term in content.lower()]
    evidence: list[dict[str, Any]] = [{"type": "model_terms", "description": "Terms contributing to the Logistic Regression TF-IDF score; associations are not causal proof.",
                                      "terms": [{"term": term, "contribution": round(value, 5)} for term, value in prediction["positive_terms"]]}]
    if suspicious:
        evidence.append({"type": "language_signal", "description": "Phrase pattern matches found in message text; review in context.", "phrases": suspicious})
    for detail in url_results:
        if detail["indicators"]:
            evidence.append({"type": "url_structure", "url": detail["url"], "indicators": detail["indicators"]})
    summary = (f"The Logistic Regression model assigned {p:.1%} phishing probability using the training corpus taxonomy. "
               f"Final triage verdict: {verdict}. This is an automated prediction, not analyst confirmation.")
    result = {
        "verdict": verdict, "model_prediction": model_prediction, "confidence": confidence,
        "phishing_probability": p, "severity": severity, "risk_score": round(min(1.0, p + min(0.12, sum(x["score"] for x in url_results) * .04)), 4),
        "summary": summary, "evidence": evidence, "suspicious_phrases": suspicious,
        "urls": url_results, "recommendations": make_recommendations(verdict, url_results),
        "model_name": "Logistic Regression", "dataset": SOURCE["name"], "automated_prediction": True,
        "analyst_confirmed": False,
    }
    created = db.utc_now()
    body_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    with db.connection() as conn:
        cur = conn.execute("INSERT INTO analyses(created_at,sender,recipient,subject,body_sha256,verdict,confidence,severity,model_name,result_json) VALUES(?,?,?,?,?,?,?,?,?,?)",
                           (created, message.sender, message.recipient, message.subject, body_hash, verdict, confidence, severity, "Logistic Regression", db.json_dump(result)))
        analysis_id = int(cur.lastrowid)
        investigation_id = None
        if verdict != "Safe Email":
            investigation_id = f"PG-{datetime.now(timezone.utc):%Y%m%d}-{analysis_id:06d}"
            conn.execute("INSERT INTO investigations(id,analysis_id,title,severity,status,updated_at) VALUES(?,?,?,?,?,?)",
                         (investigation_id, analysis_id, message.subject.strip() or "Email security review", severity, "Open", created))
        for detail in url_results:
            if detail.get("valid"):
                for kind, value in (("url", detail["url"]), ("domain", detail["host"])):
                    conn.execute("INSERT OR IGNORE INTO indicators(analysis_id,indicator_type,value,risk,created_at) VALUES(?,?,?,?,?)",
                                 (analysis_id, kind, value, detail["risk"], created))
        result["analysis_id"] = analysis_id
        result["investigation_id"] = investigation_id
        conn.execute("UPDATE analyses SET result_json=? WHERE id=?", (db.json_dump(result), analysis_id))
    return result


def parse_eml(raw: bytes) -> EmailInput:
    try:
        message = BytesParser(policy=policy.default).parsebytes(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse .eml file: {exc}") from exc
    chunks: list[str] = []
    if message.is_multipart():
        parts = message.walk()
    else:
        parts = [message]
    for part in parts:
        if part.get_content_type() == "text/plain" and part.get_content_disposition() != "attachment":
            try:
                chunks.append(str(part.get_content()))
            except (LookupError, UnicodeError, KeyError):
                payload = part.get_payload(decode=True) or b""
                chunks.append(payload.decode(part.get_content_charset() or "utf-8", errors="replace"))
    body = "\n".join(chunks)
    if not body:
        html_parts = [part for part in (message.walk() if message.is_multipart() else [message])
                      if part.get_content_type() == "text/html"]
        if html_parts:
            markup = "\n".join(str(part.get_content()) for part in html_parts)
            body = re.sub(r"(?is)<(script|style).*?</\1>", " ", markup)
            body = re.sub(r"(?s)<[^>]+>", " ", body)
            body = html.unescape(body)
    sender = parseaddr(str(message.get("From", "")))[1]
    recipient = parseaddr(str(message.get("To", "")))[1]
    subject = str(message.get("Subject", ""))
    if len(body) > MAX_TEXT_CHARS:
        body = body[:MAX_TEXT_CHARS]
    return EmailInput(sender=sender, recipient=recipient, subject=subject, body=body)


@app.get("/api/health")
def health(request: Request, response: Response) -> dict[str, Any]:
    models = registry(request)
    meta = models.artifact["metadata"] if models.artifact else None
    if not models.available:
        response.status_code = 503
    return {"status": "Connected", "model_status": "Ready" if models.available else "Unavailable",
            "version": app.version, "dataset": meta["dataset"] if meta else SOURCE,
            "dataset_rows_used": meta["dataset_rows_used"] if meta else None,
            "model_error": models.error if not models.available else None,
            "database": "Connected"}


@app.post("/api/analyze")
async def analyze(request: Request) -> dict[str, Any]:
    content_type = request.headers.get("content-type", "").lower()
    if "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=422, detail="Upload an .eml file in the 'file' field.")
        filename = getattr(upload, "filename", "") or ""
        if Path(filename).suffix.lower() != ".eml":
            raise HTTPException(status_code=415, detail="Only .eml files are accepted.")
        raw = await upload.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File exceeds the 10 MB upload limit.")
        return analyze_message(request, parse_eml(raw))
    if "application/json" not in content_type:
        raise HTTPException(status_code=415, detail="Send application/json or multipart/form-data.")
    try:
        data = EmailInput.model_validate(await request.json())
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid email analysis request: {exc}") from exc
    return analyze_message(request, data)


@app.get("/api/metrics")
def metrics(range: str = "7d") -> dict[str, Any]:
    cutoff = dt_cutoff(range)
    with db.connection() as conn:
        totals = conn.execute("SELECT COUNT(*) total, SUM(CASE WHEN verdict='Phishing Email' THEN 1 ELSE 0 END) phishing, SUM(CASE WHEN verdict='Safe Email' THEN 1 ELSE 0 END) safe, SUM(CASE WHEN severity IN ('High','Critical') THEN 1 ELSE 0 END) high_critical FROM analyses WHERE created_at >= ?", (cutoff,)).fetchone()
        dist = conn.execute("SELECT severity,COUNT(*) AS count FROM analyses WHERE created_at>=? GROUP BY severity", (cutoff,)).fetchall()
        activity = conn.execute("SELECT substr(created_at,1,10) AS day,COUNT(*) AS count FROM analyses WHERE created_at>=? GROUP BY day ORDER BY day", (cutoff,)).fetchall()
        recent = conn.execute("SELECT id,created_at,sender,subject,verdict,severity FROM analyses WHERE created_at>=? ORDER BY id DESC LIMIT 8", (cutoff,)).fetchall()
    return {"total_emails_analyzed": int(totals["total"] or 0), "phishing_detected": int(totals["phishing"] or 0),
            "safe_emails": int(totals["safe"] or 0), "high_critical": int(totals["high_critical"] or 0),
            "severity_distribution": {x["severity"]: int(x["count"]) for x in dist},
            "activity": [{"date": x["day"], "count": int(x["count"]), "label": x["day"][5:]} for x in activity],
            "recent_detections": [{"id": f"AN-{x['id']:06d}", "subject": x["subject"] or "Untitled email", "sender": x["sender"] or "—", "verdict": x["verdict"], "severity": x["severity"], "time": x["created_at"]} for x in recent]}


def analysis_record(row: Any) -> dict[str, Any]:
    return {"id": f"AN-{row['id']:06d}", "analysis_id": row["id"], "created_at": row["created_at"],
            "sender": row["sender"], "recipient": row["recipient"], "subject": row["subject"],
            "classification": row["verdict"], "verdict": row["verdict"], "confidence": row["confidence"],
            "severity": row["severity"], "model_name": row["model_name"]}


@app.get("/api/history")
def history(limit: int = 100, offset: int = 0) -> dict[str, Any]:
    if limit < 1 or limit > 500 or offset < 0:
        raise HTTPException(status_code=422, detail="limit must be 1–500 and offset non-negative")
    with db.connection() as conn:
        rows = conn.execute("SELECT * FROM analyses ORDER BY id DESC LIMIT ? OFFSET ?", (limit, offset)).fetchall()
        total = conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
    return {"items": [analysis_record(x) for x in rows], "total": total, "limit": limit, "offset": offset}


@app.get("/api/threats")
def threats(limit: int = 200, offset: int = 0, severity: str | None = None,
            classification: str | None = None, q: str | None = None) -> dict[str, Any]:
    if not 1 <= limit <= 500 or offset < 0:
        raise HTTPException(status_code=422, detail="limit must be 1–500 and offset non-negative")
    sql = "SELECT a.*,i.id investigation_id,i.status FROM analyses a LEFT JOIN investigations i ON i.analysis_id=a.id WHERE 1=1"
    args: list[Any] = []
    if severity:
        sql += " AND lower(a.severity)=lower(?)"; args.append(severity)
    if classification:
        sql += " AND lower(a.verdict)=lower(?)"; args.append(classification)
    if q:
        sql += " AND (a.subject LIKE ? OR a.sender LIKE ? OR CAST(a.id AS TEXT) LIKE ?)"; args.extend([f"%{q}%"] * 3)
    sql += " ORDER BY a.id DESC LIMIT ? OFFSET ?"; args.extend([limit, offset])
    with db.connection() as conn:
        rows = conn.execute(sql, args).fetchall()
    items = []
    for row in rows:
        result = json.loads(row["result_json"])
        items.append({**analysis_record(row), "id": row["investigation_id"] or f"AN-{row['id']:06d}",
                      "status": row["status"] or "No investigation", "evidence": result.get("evidence", []),
                      "urls": result.get("urls", [])})
    return {"items": items, "total": len(items), "limit": limit, "offset": offset}


@app.get("/api/investigations")
def investigations(limit: int = 200, offset: int = 0, status: str | None = None,
                   severity: str | None = None) -> dict[str, Any]:
    if not 1 <= limit <= 500 or offset < 0:
        raise HTTPException(status_code=422, detail="limit must be 1–500 and offset non-negative")
    sql = "SELECT i.*,a.sender,a.recipient,a.subject,a.verdict,a.confidence,a.result_json,a.created_at FROM investigations i JOIN analyses a ON a.id=i.analysis_id WHERE 1=1"
    args: list[Any] = []
    if status:
        sql += " AND lower(i.status)=lower(?)"; args.append(status)
    if severity:
        sql += " AND lower(i.severity)=lower(?)"; args.append(severity)
    sql += " ORDER BY i.updated_at DESC LIMIT ? OFFSET ?"; args.extend([limit, offset])
    with db.connection() as conn:
        rows = conn.execute(sql, args).fetchall()
    return {"items": [{"id": r["id"], "analysis_id": r["analysis_id"], "title": r["title"],
                       "severity": r["severity"], "status": r["status"], "analyst": r["analyst"],
                       "analyst_notes": r["analyst_notes"], "analyst_confirmed": bool(r["analyst_confirmed"]),
                       "sender": r["sender"], "subject": r["subject"], "classification": r["verdict"],
                       "evidence": json.loads(r["result_json"]).get("evidence", []), "created_at": r["created_at"],
                       "updated_at": r["updated_at"]} for r in rows], "total": len(rows)}


@app.post("/api/investigations", status_code=201)
def create_investigation(data: InvestigationCreate) -> dict[str, Any]:
    now = db.utc_now()
    with db.connection() as conn:
        analysis = conn.execute("SELECT id,severity,subject FROM analyses WHERE id=?", (data.analysis_id,)).fetchone()
        if not analysis:
            raise HTTPException(status_code=404, detail="Analysis not found")
        investigation_id = f"PG-MANUAL-{data.analysis_id:06d}-{int(datetime.now(timezone.utc).timestamp())}"
        try:
            conn.execute("INSERT INTO investigations(id,analysis_id,title,severity,status,analyst,analyst_notes,updated_at) VALUES(?,?,?,?,?,?,?,?)",
                         (investigation_id, data.analysis_id, data.title, analysis["severity"], data.status, data.analyst, data.analyst_notes, now))
        except Exception as exc:
            raise HTTPException(status_code=409, detail=f"Could not create investigation: {exc}") from exc
    return {"id": investigation_id, "analysis_id": data.analysis_id, "status": data.status, "updated_at": now}


@app.patch("/api/investigations/{investigation_id}")
def update_investigation(investigation_id: str, data: InvestigationUpdate) -> dict[str, Any]:
    changes = data.model_dump(exclude_unset=True)
    if not changes:
        raise HTTPException(status_code=422, detail="Provide at least one field to update")
    if "status" in changes and changes["status"] not in {"Open", "In Progress", "Resolved", "Closed"}:
        raise HTTPException(status_code=422, detail="status must be Open, In Progress, Resolved, or Closed")
    if "analyst_confirmed" in changes:
        changes["analyst_confirmed"] = int(changes["analyst_confirmed"])
    changes["updated_at"] = db.utc_now()
    setters = ",".join(f"{key}=?" for key in changes)
    with db.connection() as conn:
        cur = conn.execute(f"UPDATE investigations SET {setters} WHERE id=?", (*changes.values(), investigation_id))
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Investigation not found")
        row = conn.execute("SELECT * FROM investigations WHERE id=?", (investigation_id,)).fetchone()
    return {**dict(row), "analyst_confirmed": bool(row["analyst_confirmed"])}


@app.get("/api/indicators")
def indicators(limit: int = 300, offset: int = 0, type: str | None = None, q: str | None = None) -> dict[str, Any]:
    if not 1 <= limit <= 1000 or offset < 0:
        raise HTTPException(status_code=422, detail="limit must be 1–1000 and offset non-negative")
    sql = "SELECT * FROM indicators WHERE 1=1"; args: list[Any] = []
    if type:
        sql += " AND lower(indicator_type)=lower(?)"; args.append(type)
    if q:
        sql += " AND value LIKE ?"; args.append(f"%{q}%")
    sql += " ORDER BY id DESC LIMIT ? OFFSET ?"; args.extend([limit, offset])
    with db.connection() as conn:
        rows = conn.execute(sql, args).fetchall()
    return {"items": [{"id": r["id"], "type": r["indicator_type"], "value": r["value"],
                       "risk": r["risk"], "source": "Email URL structural analysis", "updated_at": r["created_at"],
                       "analysis_id": r["analysis_id"]} for r in rows], "total": len(rows)}


@app.get("/api/model/performance")
def model_performance(request: Request) -> dict[str, Any]:
    try:
        return require_model(request).performance()
    except ModelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/model/explainability")
def model_explainability(request: Request) -> dict[str, Any]:
    try:
        return require_model(request).explainability()
    except ModelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


KNOWLEDGE = [
    {"title": "CISA Secure Our World: Recognize and report phishing", "url": "https://www.cisa.gov/sites/default/files/2024-09/Secure-Our-World-4-Easy-Ways-Stay-Safe-Online-Tip-Sheet.pdf", "terms": {"phishing", "report", "link", "urgent", "email", "message", "recognize"}, "text": "CISA advises recognizing phishing messages, avoiding engagement with suspicious attempts, reporting them, and deleting them. Verify a request through an established channel rather than trusting message links."},
    {"title": "FTC Consumer Advice: How to Avoid a Scam", "url": "https://consumer.ftc.gov/articles/how-avoid-scam", "terms": {"verify", "link", "information", "request", "company", "scam", "contact"}, "text": "The FTC advises not giving personal or financial information in response to an unexpected request. If a message claims to come from a company, contact it through a website or channel already known to be trustworthy instead of using the message link."},
]


@app.post("/api/assistant")
def assistant(data: AssistantInput) -> dict[str, Any]:
    question = data.question.strip()
    id_match = re.search(r"\bPG-[A-Z0-9-]+\b", question, re.I)
    if id_match:
        with db.connection() as conn:
            row = conn.execute("SELECT i.*,a.sender,a.subject,a.result_json,a.verdict,a.created_at FROM investigations i JOIN analyses a ON a.id=i.analysis_id WHERE upper(i.id)=upper(?)", (id_match.group(0),)).fetchone()
        if row:
            result = json.loads(row["result_json"])
            return {"answer": f"Investigation {row['id']} is {row['status']} ({row['severity']}). Automated email verdict: {row['verdict']}. Analyst confirmed: {'yes' if row['analyst_confirmed'] else 'no'}. Notes: {row['analyst_notes'] or 'none recorded'}. Evidence: " + "; ".join(e.get("description", str(e)) for e in result.get("evidence", [])),
                    "sources": [{"title": f"Investigation {row['id']}", "url": f"/api/investigations?limit=200"}], "grounding": "SQLite investigation record"}
        return {"answer": "No investigation with that ID was found in the local database.", "sources": [], "grounding": "SQLite lookup"}
    words = {x.lower() for x in re.findall(r"[a-zA-Z]{3,}", question)}
    scored = sorted(((len(words & item["terms"]), item) for item in KNOWLEDGE), key=lambda x: x[0], reverse=True)
    if not scored or scored[0][0] == 0:
        return {"answer": "I can answer phishing safety questions from the linked CISA and FTC references, or summarize a local investigation when you include its PG-… ID. Ask a more specific question about message links, reporting, or unexpected information requests.", "sources": [], "grounding": "No matching knowledge source"}
    top = [item for score, item in scored if score == scored[0][0]]
    return {"answer": " ".join(item["text"] for item in top), "sources": [{"title": item["title"], "url": item["url"]} for item in top], "grounding": "Retrieved source summaries; no language model generation"}


@app.get("/api/reports")
def reports() -> dict[str, Any]:
    cutoff = dt_cutoff("30d")
    with db.connection() as conn:
        total = conn.execute("SELECT COUNT(*) FROM analyses WHERE created_at>=?", (cutoff,)).fetchone()[0]
        updated = conn.execute("SELECT MAX(created_at) FROM analyses WHERE created_at>=?", (cutoff,)).fetchone()[0]
    return {"reports": [{"id": "security-summary-30d", "name": "Email security summary", "period": "Last 30 days", "updated_at": updated or "No analyses recorded"}], "analysis_count": total}


@app.get("/api/reports/{report_id}/pdf")
def report_pdf(report_id: str) -> Response:
    if report_id != "security-summary-30d":
        raise HTTPException(status_code=404, detail="Report not found")
    cutoff = dt_cutoff("30d")
    with db.connection() as conn:
        totals = conn.execute("SELECT COUNT(*) total,SUM(CASE WHEN verdict='Phishing Email' THEN 1 ELSE 0 END) phishing,SUM(CASE WHEN verdict='Needs Review' THEN 1 ELSE 0 END) review,SUM(CASE WHEN verdict='Safe Email' THEN 1 ELSE 0 END) safe,SUM(CASE WHEN severity IN ('High','Critical') THEN 1 ELSE 0 END) high FROM analyses WHERE created_at>=?", (cutoff,)).fetchone()
        rows = conn.execute("SELECT created_at,subject,sender,verdict,severity FROM analyses WHERE created_at>=? ORDER BY id DESC LIMIT 50", (cutoff,)).fetchall()
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    y = height - 55
    pdf.setTitle("PhishGuard AI Email Security Summary")
    pdf.setFont("Helvetica-Bold", 16); pdf.drawString(48, y, "PhishGuard AI — Email Security Summary"); y -= 24
    pdf.setFont("Helvetica", 9); pdf.drawString(48, y, f"Generated: {db.utc_now()} · Period: Last 30 days · Source: local analysis database"); y -= 25
    pdf.setFont("Helvetica-Bold", 10)
    for label, value in (("Emails analyzed", totals["total"] or 0), ("Phishing predictions", totals["phishing"] or 0), ("Needs analyst review", totals["review"] or 0), ("Safe predictions", totals["safe"] or 0), ("High / critical severity", totals["high"] or 0)):
        pdf.drawString(48, y, f"{label}: {value}"); y -= 16
    y -= 9; pdf.setFont("Helvetica-Bold", 11); pdf.drawString(48, y, "Recent analysis records"); y -= 18
    pdf.setFont("Helvetica-Bold", 8); pdf.drawString(48, y, "TIME"); pdf.drawString(145, y, "SUBJECT"); pdf.drawString(360, y, "VERDICT"); pdf.drawString(480, y, "SEVERITY"); y -= 12
    pdf.setFont("Helvetica", 7.5)
    for row in rows:
        if y < 50:
            pdf.showPage(); y = height - 50; pdf.setFont("Helvetica", 7.5)
        subject = (row["subject"] or "Untitled")[:38]
        pdf.drawString(48, y, row["created_at"][:19]); pdf.drawString(145, y, subject)
        pdf.drawString(360, y, row["verdict"][:20]); pdf.drawString(480, y, row["severity"]); y -= 12
    y -= 10
    if y > 35:
        pdf.setFont("Helvetica-Oblique", 8); pdf.drawString(48, y, "Predictions are automated triage output and are not analyst-confirmed findings.")
    pdf.save(); buffer.seek(0)
    return StreamingResponse(buffer, media_type="application/pdf", headers={"Content-Disposition": "attachment; filename=phishguard-security-summary.pdf"})


@app.get("/api/url-analysis")
def url_analysis(url: str = Query(min_length=1, max_length=2048)) -> dict[str, Any]:
    result = inspect_url(url)
    if not result.get("valid"):
        raise HTTPException(status_code=422, detail="Invalid URL")
    return result


@app.get("/api")
def api_root() -> dict[str, str]:
    return {"service": "PhishGuard AI API", "docs": "/docs", "health": "/api/health"}


# The existing UI stays intact and is served by FastAPI on the same origin.
app.mount("/", StaticFiles(directory=ROOT, html=True, check_dir=False), name="frontend")
