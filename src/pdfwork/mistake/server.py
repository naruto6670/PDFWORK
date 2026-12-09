"""FastAPI backend server for the PDFWork Local/Remote AI Mistake Management System."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import os
import secrets
import shutil
import threading
import time
import urllib.parse
import uuid
import webbrowser
from pathlib import Path
from typing import Any, Literal

import httpx
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from pdfwork.mistake import resolve_data_dir
from pdfwork.mistake.ai_client import AIClient, AIConfigStore
from pdfwork.mistake.db import MistakeDB
from pdfwork.mistake.paper_exporter import export_answer_paper, export_question_paper
from pdfwork.mistake.pdf_cropper import (
    crop_and_stitch_regions,
    detect_question_blocks,
    get_pdf_page_count,
    ingest_image_bytes,
    render_preview_png,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
_SESSION_COOKIE = "pdfwork_session"


# ---------- Pydantic Schemas ----------


class LoginPayload(BaseModel):
    password: str


class SubjectCreate(BaseModel):
    name: str
    color: str = "#2563eb"


class ErrorReasonsPayload(BaseModel):
    reasons: list[str]


class DocLinkPayload(BaseModel):
    file_path: str
    title: str = ""
    subject_id: int | None = None


class RegionBox(BaseModel):
    page: int = Field(..., ge=0)
    x0: float = Field(..., ge=0.0, le=1.0)
    y0: float = Field(..., ge=0.0, le=1.0)
    x1: float = Field(..., ge=0.0, le=1.0)
    y1: float = Field(..., ge=0.0, le=1.0)


class MistakeFromCropPayload(BaseModel):
    doc_id: int
    subject_id: int
    question_regions: list[RegionBox]
    answer_regions: list[RegionBox] = Field(default_factory=list)
    chapter: str = ""
    tags: list[str] = Field(default_factory=list)
    error_reason: str = ""
    difficulty: int = 3
    user_note: str = ""
    whiten: bool = True
    auto_analyze: bool = False


class AttachAnswerCropPayload(BaseModel):
    doc_id: int
    answer_regions: list[RegionBox]
    whiten: bool = True


class MistakeUpdatePayload(BaseModel):
    subject_id: int | None = None
    chapter: str | None = None
    tags: list[str] | None = None
    error_reason: str | None = None
    difficulty: int | None = None
    question_text: str | None = None
    answer_text: str | None = None
    ai_analysis: str | None = None
    user_note: str | None = None
    mastery: Literal["new", "learning", "mastered"] | None = None
    due_date: str | None = None


class ReviewPayload(BaseModel):
    rating: Literal["again", "hard", "good"]


class AnalyzePayload(BaseModel):
    include_answer_img: bool = True


class FollowupChatPayload(BaseModel):
    question: str
    attach_image: bool = False


class AITestPayload(BaseModel):
    provider_id: str


class ExportPaperPayload(BaseModel):
    mistake_ids: list[int]
    kind: Literal["questions", "answers"] = "questions"
    title: str = ""
    answer_space_pt: float = 130.0


# ---------- Auth Helper ----------


class _SessionAuth:
    def __init__(self, data_dir: Path, password: str) -> None:
        self.password = password.strip()
        secret_file = data_dir / ".session_secret"
        if secret_file.is_file():
            self._secret = secret_file.read_text(encoding="utf-8").strip().encode("utf-8")
        else:
            token = secrets.token_hex(32)
            secret_file.write_text(token, encoding="utf-8")
            self._secret = token.encode("utf-8")

    @property
    def enabled(self) -> bool:
        return bool(self.password)

    def make_token(self) -> str:
        msg = f"pdfwork:{hashlib.sha256(self.password.encode('utf-8')).hexdigest()}".encode("utf-8")
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def verify_password(self, candidate: str) -> bool:
        return hmac.compare_digest(candidate.strip(), self.password)

    def verify_cookie(self, cookie_val: str | None) -> bool:
        if not self.enabled:
            return True
        if not cookie_val:
            return False
        return hmac.compare_digest(cookie_val, self.make_token())


# ---------- App Factory ----------


def create_app(
    data_dir: Path | str | None = None,
    *,
    access_password: str | None = None,
    ai_transport: httpx.BaseTransport | None = None,
) -> FastAPI:
    root_dir = resolve_data_dir(data_dir)
    db = MistakeDB(root_dir)
    ai_store = AIConfigStore(root_dir)
    ai_client = AIClient(ai_store, transport=ai_transport)

    raw_pw = (
        access_password
        if access_password is not None
        else os.environ.get("PDFWORK_ACCESS_PASSWORD", "")
    )
    auth = _SessionAuth(root_dir, raw_pw)

    app = FastAPI(title="PDFWork AI Mistake Book", version="0.1.0")
    app.state.data_dir = root_dir
    app.state.db = db
    app.state.ai_store = ai_store
    app.state.ai_client = ai_client

    @app.middleware("http")
    async def auth_middleware(request: Request, call_next: Any) -> Response:
        path = request.url.path
        if auth.enabled and (path.startswith("/api/") or path.startswith("/media/")):
            if path not in ("/api/auth/login", "/api/auth/logout", "/api/auth/status"):
                if not auth.verify_cookie(request.cookies.get(_SESSION_COOKIE)):
                    return JSONResponse(status_code=401, content={"detail": "需要输入访问密码登录"})
        return await call_next(request)

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index_page() -> HTMLResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            return HTMLResponse("<h1>PDFWork Mistake Book</h1><p>Static UI missing.</p>")
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    # ---------- Auth ----------

    @app.get("/api/auth/status")
    def auth_status(request: Request) -> dict[str, Any]:
        return {
            "auth_required": auth.enabled,
            "authenticated": auth.verify_cookie(request.cookies.get(_SESSION_COOKIE)),
        }

    @app.post("/api/auth/login")
    def auth_login(payload: LoginPayload, response: Response) -> dict[str, Any]:
        if not auth.enabled:
            return {"ok": True}
        if not auth.verify_password(payload.password):
            raise HTTPException(status_code=401, detail="访问密码错误")
        response.set_cookie(
            key=_SESSION_COOKIE,
            value=auth.make_token(),
            httponly=True,
            samesite="lax",
            max_age=60 * 60 * 24 * 30,
        )
        return {"ok": True}

    @app.post("/api/auth/logout")
    def auth_logout(response: Response) -> dict[str, Any]:
        response.delete_cookie(_SESSION_COOKIE)
        return {"ok": True}

    # ---------- Media ----------

    @app.get("/media/{rel_path:path}")
    def serve_media(rel_path: str) -> FileResponse:
        crops_root = (root_dir / "crops").resolve()
        target = (root_dir / rel_path).resolve()
        if not target.is_file() or not target.is_relative_to(crops_root):
            raise HTTPException(status_code=404, detail="图片不存在")
        return FileResponse(str(target), media_type="image/png")

    # ---------- Overview & Subjects ----------

    @app.get("/api/overview")
    def api_overview() -> dict[str, Any]:
        return db.get_overview()

    @app.post("/api/subjects")
    def api_create_subject(payload: SubjectCreate) -> dict[str, Any]:
        try:
            return db.create_subject(payload.name, payload.color)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/subjects/{subject_id}")
    def api_delete_subject(subject_id: int) -> dict[str, Any]:
        try:
            ok = db.delete_subject(subject_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not ok:
            raise HTTPException(status_code=404, detail="科目不存在")
        return {"ok": True}

    @app.put("/api/settings/error-reasons")
    def api_update_error_reasons(payload: ErrorReasonsPayload) -> dict[str, Any]:
        return {"error_reasons": db.set_error_reasons(payload.reasons)}

    # ---------- PDF Documents ----------

    @app.get("/api/docs")
    def api_list_docs() -> list[dict[str, Any]]:
        docs = db.list_docs()
        for d in docs:
            d["exists"] = Path(d["file_path"]).is_file()
        return docs

    @app.post("/api/docs/upload")
    async def api_upload_doc(
        file: UploadFile = File(...),
        subject_id: int | None = Form(default=None),
        title: str = Form(default=""),
    ) -> dict[str, Any]:
        orig_name = Path(file.filename or "document.pdf").name
        if not orig_name.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="仅支持上传 .pdf 文件")

        safe_stem = "".join(c if c.isalnum() or c in "._- " else "_" for c in Path(orig_name).stem).strip() or "doc"
        dest = root_dir / "pdfs" / f"{uuid.uuid4().hex[:8]}_{safe_stem}.pdf"
        content = await file.read()
        dest.write_bytes(content)

        try:
            page_count = get_pdf_page_count(dest)
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"PDF 解析失败: {exc}") from exc

        doc_title = title.strip() or Path(orig_name).stem
        return db.add_doc(
            title=doc_title,
            file_path=str(dest),
            subject_id=subject_id,
            page_count=page_count,
            source_mode="uploaded",
        )

    @app.post("/api/docs/link")
    def api_link_doc(payload: DocLinkPayload) -> dict[str, Any]:
        pdf_path = Path(payload.file_path.strip().strip('"')).expanduser()
        if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
            raise HTTPException(status_code=400, detail=f"找不到有效的本地 PDF 文件: {pdf_path}")
        try:
            page_count = get_pdf_page_count(pdf_path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"PDF 解析失败: {exc}") from exc

        return db.add_doc(
            title=payload.title.strip() or pdf_path.stem,
            file_path=str(pdf_path.resolve()),
            subject_id=payload.subject_id,
            page_count=page_count,
            source_mode="linked",
        )

    @app.delete("/api/docs/{doc_id}")
    def api_delete_doc(doc_id: int) -> dict[str, Any]:
        doc = db.delete_doc(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="PDF 文档不存在")
        if doc.get("source_mode") == "uploaded":
            p = Path(doc["file_path"])
            if p.is_file() and p.resolve().is_relative_to((root_dir / "pdfs").resolve()):
                p.unlink(missing_ok=True)
        return {"ok": True}

    @app.get("/api/docs/{doc_id}/page/{page_num}")
    def api_doc_page_preview(
        doc_id: int,
        page_num: int,
        whiten: bool = Query(default=True),
        dpi: int = Query(default=150, ge=72, le=260),
    ) -> Response:
        doc = db.get_doc(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="PDF 文档不存在")
        pdf_path = Path(doc["file_path"])
        if not pdf_path.is_file():
            raise HTTPException(status_code=404, detail="底层 PDF 文件已移动或删除")
        try:
            png = render_preview_png(
                pdf_path,
                page_num - 1,
                root_dir / "cache",
                dpi=dpi,
                whiten=whiten,
            )
        except IndexError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(content=png, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})

    @app.post("/api/docs/{doc_id}/page/{page_num}/auto-split")
    def api_doc_auto_split(doc_id: int, page_num: int) -> dict[str, Any]:
        doc = db.get_doc(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="PDF 文档不存在")
        pdf_path = Path(doc["file_path"])
        if not pdf_path.is_file():
            raise HTTPException(status_code=404, detail="底层 PDF 文件不存在")
        try:
            blocks = detect_question_blocks(pdf_path, page_num - 1)
        except IndexError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"page": page_num, "blocks": blocks}

    # ---------- Mistakes CRUD & Ingest ----------

    def _run_optional_auto_analyze(mistake: dict[str, Any]) -> dict[str, Any]:
        try:
            res = ai_client.analyze_mistake(mistake, root_dir, include_answer_img=True)
            update_fields: dict[str, Any] = {"ai_analysis": res["analysis"]}
            if not mistake.get("chapter") and res.get("suggested_chapter"):
                update_fields["chapter"] = res["suggested_chapter"]
            if not mistake.get("tags") and res.get("suggested_tags"):
                update_fields["tags"] = res["suggested_tags"]
            updated = db.update_mistake(mistake["id"], **update_fields)
            return updated or mistake
        except Exception as exc:
            mistake["ai_warning"] = str(exc)
            return mistake

    @app.post("/api/mistakes/from-crop")
    def api_mistake_from_crop(payload: MistakeFromCropPayload) -> dict[str, Any]:
        doc = db.get_doc(payload.doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="PDF 文档不存在")
        pdf_path = Path(doc["file_path"])
        if not pdf_path.is_file():
            raise HTTPException(status_code=404, detail="PDF 文件不存在")
        if not db.get_subject(payload.subject_id):
            raise HTTPException(status_code=400, detail="科目不存在")

        crop_folder = root_dir / "crops" / uuid.uuid4().hex[:12]
        crop_folder.mkdir(parents=True, exist_ok=True)

        try:
            q_png, q_text, q_pages = crop_and_stitch_regions(
                pdf_path,
                [r.model_dump() for r in payload.question_regions],
                dpi=240,
                whiten=payload.whiten,
            )
            q_file = crop_folder / "question.png"
            q_file.write_bytes(q_png)
            q_rel = q_file.relative_to(root_dir).as_posix()

            a_rel = ""
            a_text = ""
            if payload.answer_regions:
                a_png, a_text, _ = crop_and_stitch_regions(
                    pdf_path,
                    [r.model_dump() for r in payload.answer_regions],
                    dpi=240,
                    whiten=payload.whiten,
                )
                a_file = crop_folder / "answer.png"
                a_file.write_bytes(a_png)
                a_rel = a_file.relative_to(root_dir).as_posix()
        except Exception as exc:
            shutil.rmtree(crop_folder, ignore_errors=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        item = db.create_mistake(
            subject_id=payload.subject_id,
            doc_id=payload.doc_id,
            source_pages=q_pages,
            chapter=payload.chapter,
            tags=payload.tags,
            error_reason=payload.error_reason,
            difficulty=payload.difficulty,
            question_img=q_rel,
            question_text=q_text,
            answer_img=a_rel,
            answer_text=a_text,
            user_note=payload.user_note,
        )
        if payload.auto_analyze:
            item = _run_optional_auto_analyze(item)
        return item

    @app.post("/api/mistakes/from-paste")
    async def api_mistake_from_paste(
        question_file: UploadFile = File(...),
        answer_file: UploadFile | None = File(default=None),
        subject_id: int = Form(...),
        chapter: str = Form(default=""),
        tags: str = Form(default=""),
        error_reason: str = Form(default=""),
        difficulty: int = Form(default=3),
        user_note: str = Form(default=""),
        whiten: bool = Form(default=True),
        auto_analyze: bool = Form(default=False),
    ) -> dict[str, Any]:
        if not db.get_subject(subject_id):
            raise HTTPException(status_code=400, detail="科目不存在")

        crop_folder = root_dir / "crops" / uuid.uuid4().hex[:12]
        crop_folder.mkdir(parents=True, exist_ok=True)
        try:
            q_raw = await question_file.read()
            q_png, q_text = ingest_image_bytes(q_raw, whiten=whiten)
            q_file = crop_folder / "question.png"
            q_file.write_bytes(q_png)
            q_rel = q_file.relative_to(root_dir).as_posix()

            a_rel = ""
            a_text = ""
            if answer_file is not None:
                a_raw = await answer_file.read()
                if a_raw:
                    a_png, a_text = ingest_image_bytes(a_raw, whiten=whiten)
                    a_file = crop_folder / "answer.png"
                    a_file.write_bytes(a_png)
                    a_rel = a_file.relative_to(root_dir).as_posix()
        except Exception as exc:
            shutil.rmtree(crop_folder, ignore_errors=True)
            raise HTTPException(status_code=400, detail=f"图片处理失败: {exc}") from exc

        tag_list = [t.strip() for t in tags.replace("，", ",").split(",") if t.strip()]
        item = db.create_mistake(
            subject_id=subject_id,
            chapter=chapter,
            tags=tag_list,
            error_reason=error_reason,
            difficulty=difficulty,
            question_img=q_rel,
            question_text=q_text,
            answer_img=a_rel,
            answer_text=a_text,
            user_note=user_note,
        )
        if auto_analyze:
            item = _run_optional_auto_analyze(item)
        return item

    @app.post("/api/mistakes/{mistake_id}/attach-answer-image")
    async def api_attach_answer_image(
        mistake_id: int,
        answer_file: UploadFile = File(...),
        whiten: bool = Form(default=True),
    ) -> dict[str, Any]:
        item = db.get_mistake(mistake_id)
        if not item:
            raise HTTPException(status_code=404, detail="错题不存在")
        q_rel = item.get("question_img") or ""
        folder = (root_dir / q_rel).parent if q_rel else (root_dir / "crops" / uuid.uuid4().hex[:12])
        folder.mkdir(parents=True, exist_ok=True)

        a_raw = await answer_file.read()
        a_png, a_text = ingest_image_bytes(a_raw, whiten=whiten)
        a_file = folder / "answer.png"
        a_file.write_bytes(a_png)
        a_rel = a_file.relative_to(root_dir).as_posix()

        updated = db.update_mistake(
            mistake_id,
            answer_img=a_rel,
            answer_text=a_text or item.get("answer_text") or "",
        )
        return updated or item

    @app.post("/api/mistakes/{mistake_id}/attach-answer-crop")
    def api_attach_answer_crop(mistake_id: int, payload: AttachAnswerCropPayload) -> dict[str, Any]:
        item = db.get_mistake(mistake_id)
        if not item:
            raise HTTPException(status_code=404, detail="错题不存在")
        doc = db.get_doc(payload.doc_id)
        if not doc or not Path(doc["file_path"]).is_file():
            raise HTTPException(status_code=404, detail="PDF 文档不存在")

        q_rel = item.get("question_img") or ""
        folder = (root_dir / q_rel).parent if q_rel else (root_dir / "crops" / uuid.uuid4().hex[:12])
        folder.mkdir(parents=True, exist_ok=True)

        a_png, a_text, _ = crop_and_stitch_regions(
            Path(doc["file_path"]),
            [r.model_dump() for r in payload.answer_regions],
            dpi=240,
            whiten=payload.whiten,
        )
        a_file = folder / "answer.png"
        a_file.write_bytes(a_png)
        a_rel = a_file.relative_to(root_dir).as_posix()
        updated = db.update_mistake(mistake_id, answer_img=a_rel, answer_text=a_text)
        return updated or item

    @app.get("/api/mistakes")
    def api_list_mistakes(
        subject_id: int | None = None,
        chapter: str | None = None,
        error_reason: str | None = None,
        mastery: str | None = None,
        q: str | None = None,
        due_only: bool = False,
    ) -> list[dict[str, Any]]:
        return db.list_mistakes(
            subject_id=subject_id,
            chapter=chapter,
            error_reason=error_reason,
            mastery=mastery,
            query=q,
            due_only=due_only,
        )

    @app.get("/api/mistakes/{mistake_id}")
    def api_get_mistake(mistake_id: int) -> dict[str, Any]:
        item = db.get_mistake(mistake_id)
        if not item:
            raise HTTPException(status_code=404, detail="错题不存在")
        item["messages"] = db.list_messages(mistake_id)
        return item

    @app.patch("/api/mistakes/{mistake_id}")
    def api_update_mistake(mistake_id: int, payload: MistakeUpdatePayload) -> dict[str, Any]:
        updated = db.update_mistake(mistake_id, **payload.model_dump(exclude_unset=True))
        if not updated:
            raise HTTPException(status_code=404, detail="错题不存在")
        return updated

    @app.delete("/api/mistakes/{mistake_id}")
    def api_delete_mistake(mistake_id: int) -> dict[str, Any]:
        deleted = db.delete_mistake(mistake_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="错题不存在")
        q_rel = deleted.get("question_img") or ""
        if q_rel:
            folder = (root_dir / q_rel).resolve().parent
            crops_root = (root_dir / "crops").resolve()
            if folder.is_dir() and folder != crops_root and folder.is_relative_to(crops_root):
                shutil.rmtree(folder, ignore_errors=True)
        return {"ok": True}

    # ---------- AI Analyze & Follow-up Chat ----------

    @app.post("/api/mistakes/{mistake_id}/ai-analyze")
    def api_ai_analyze(mistake_id: int, payload: AnalyzePayload) -> dict[str, Any]:
        item = db.get_mistake(mistake_id)
        if not item:
            raise HTTPException(status_code=404, detail="错题不存在")
        try:
            res = ai_client.analyze_mistake(
                item, root_dir, include_answer_img=payload.include_answer_img
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        update_fields: dict[str, Any] = {"ai_analysis": res["analysis"]}
        if not item.get("chapter") and res.get("suggested_chapter"):
            update_fields["chapter"] = res["suggested_chapter"]
        if not item.get("tags") and res.get("suggested_tags"):
            update_fields["tags"] = res["suggested_tags"]

        updated = db.update_mistake(mistake_id, **update_fields) or item
        return {
            "mistake": updated,
            "model_used": res["model_used"],
            "used_vision": res["used_vision"],
            "suggested_chapter": res["suggested_chapter"],
            "suggested_tags": res["suggested_tags"],
        }

    @app.post("/api/mistakes/{mistake_id}/ai-chat")
    def api_ai_chat(mistake_id: int, payload: FollowupChatPayload) -> dict[str, Any]:
        item = db.get_mistake(mistake_id)
        if not item:
            raise HTTPException(status_code=404, detail="错题不存在")
        q = payload.question.strip()
        if not q:
            raise HTTPException(status_code=400, detail="追问内容不能为空")

        history = db.list_messages(mistake_id)
        try:
            res = ai_client.followup_chat(
                item,
                history,
                q,
                root_dir,
                attach_image=payload.attach_image,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        user_msg = db.add_message(mistake_id, "user", q)
        asst_msg = db.add_message(mistake_id, "assistant", res["reply"], res["model_used"])
        return {
            "user_message": user_msg,
            "assistant_message": asst_msg,
            "model_used": res["model_used"],
            "used_vision": res["used_vision"],
        }

    @app.delete("/api/mistakes/{mistake_id}/ai-chat")
    def api_clear_ai_chat(mistake_id: int) -> dict[str, Any]:
        db.clear_messages(mistake_id)
        return {"ok": True}

    # ---------- Review Queue (SM-2) ----------

    @app.get("/api/review/due")
    def api_review_due(subject_id: int | None = None) -> list[dict[str, Any]]:
        return db.list_mistakes(subject_id=subject_id, due_only=True)

    @app.post("/api/review/{mistake_id}")
    def api_submit_review(mistake_id: int, payload: ReviewPayload) -> dict[str, Any]:
        updated = db.record_review(mistake_id, payload.rating)
        if not updated:
            raise HTTPException(status_code=404, detail="错题不存在")
        return updated

    # ---------- Printable Paper Export ----------

    @app.post("/api/export/paper")
    def api_export_paper(payload: ExportPaperPayload) -> FileResponse:
        if not payload.mistake_ids:
            raise HTTPException(status_code=400, detail="请至少勾选一道错题")
        items = db.list_mistakes(ids=payload.mistake_ids)
        # Preserve caller-selected order
        by_id = {m["id"]: m for m in items}
        ordered = [by_id[mid] for mid in payload.mistake_ids if mid in by_id]
        if not ordered:
            raise HTTPException(status_code=404, detail="未找到选中的错题")

        ts = int(time.time())
        if payload.kind == "answers":
            title = payload.title.strip() or "PDFWork 错题解析卷"
            filename = f"错题解析卷_{ts}.pdf"
            out_path = root_dir / "exports" / filename
            export_answer_paper(ordered, root_dir, out_path, title=title)
        else:
            title = payload.title.strip() or "PDFWork 错题重做卷"
            filename = f"错题重做卷_{ts}.pdf"
            out_path = root_dir / "exports" / filename
            export_question_paper(
                ordered,
                root_dir,
                out_path,
                title=title,
                answer_space_pt=max(40.0, min(320.0, float(payload.answer_space_pt))),
            )

        encoded = urllib.parse.quote(filename)
        return FileResponse(
            str(out_path),
            media_type="application/pdf",
            headers={"Content-Disposition": f"attachment; filename*=UTF-8''{encoded}"},
        )

    # ---------- AI Provider Configuration ----------

    @app.get("/api/ai/config")
    def api_get_ai_config() -> dict[str, Any]:
        return ai_store.to_safe_dict()

    @app.put("/api/ai/config")
    def api_put_ai_config(payload: dict[str, Any]) -> dict[str, Any]:
        ai_store.update_from_payload(payload)
        return ai_store.to_safe_dict()

    @app.post("/api/ai/test")
    def api_test_ai_provider(payload: AITestPayload) -> dict[str, Any]:
        try:
            return ai_client.test_provider(payload.provider_id)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


def run_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    data_dir: Path | str | None = None,
    open_browser: bool = True,
) -> None:
    app = create_app(data_dir=data_dir)
    browse_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{browse_host}:{port}"

    if open_browser:
        def _open() -> None:
            time.sleep(1.0)
            webbrowser.open(url)

        threading.Thread(target=_open, daemon=True).start()

    print(f"[PDFWork 错题本] 服务已启动: {url} (监听 {host}:{port}，数据目录: {app.state.data_dir})")
    uvicorn.run(app, host=host, port=port, log_level="info")


def main() -> None:
    parser = argparse.ArgumentParser(prog="pdfwork-web", description="PDFWork AI 错题管理系统 Web 服务")
    parser.add_argument("--host", default=os.environ.get("PDFWORK_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PDFWORK_PORT", "8765")))
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    run_server(
        host=args.host,
        port=args.port,
        data_dir=args.data_dir,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
