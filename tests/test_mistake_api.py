"""End-to-end API tests for the FastAPI Mistake Management backend."""

from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
import pymupdf
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from pdfwork.mistake.server import create_app
from pdfwork.pdf_builder import resolve_cjk_font_path


def _make_exam_pdf(path: Path) -> None:
    font_path = resolve_cjk_font_path()
    font = ImageFont.truetype(str(font_path), 36) if font_path else ImageFont.load_default()

    doc = pymupdf.open()
    for page_idx, lines in enumerate(
        [
            [
                "1. 求极限 lim (sin x / x) 当 x 趋近于 0 的值。",
                "2. 设矩阵 A 满足 A^2 = A，证明 A 的特征值只能为 0 或 1。",
            ],
            [
                "参考答案：1. 原极限等于 1。",
                "2. 设 Ax = kx，则 A^2 x = k^2 x = kx。",
            ],
        ]
    ):
        img = Image.new("RGB", (1100, 1500), (210, 210, 210))
        draw = ImageDraw.Draw(img)
        y = 140
        for line in lines:
            draw.text((80, y), line, fill=(25, 25, 25), font=font)
            y += 280
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        pg = doc.new_page(width=595, height=842)
        pg.insert_image(pg.rect, stream=buf.getvalue())

    doc.save(str(path))
    doc.close()


def test_mistake_api_end_to_end_flow(tmp_path: Path) -> None:
    def _mock_ai(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "### 解析\n由重要极限 $\\lim_{x\\to 0}\\frac{\\sin x}{x}=1$。\n```json\n{\"chapter\":\"极限与连续\",\"tags\":[\"重要极限\"]}\n```"
                        }
                    }
                ]
            },
        )

    app = create_app(data_dir=tmp_path / "data", ai_transport=httpx.MockTransport(_mock_ai))
    client = TestClient(app)

    # 1. Overview & configure AI
    ov = client.get("/api/overview").json()
    assert len(ov["subjects"]) == 4
    math_id = ov["subjects"][0]["id"]

    client.put(
        "/api/ai/config",
        json={
            "providers": [
                {
                    "id": "mock_vl",
                    "name": "Mock Vision",
                    "protocol": "openai",
                    "base_url": "https://mock.local/v1",
                    "api_key": "sk-test",
                    "model": "mock-vl",
                    "supports_vision": True,
                }
            ],
            "vision_provider_id": "mock_vl",
            "text_provider_id": "mock_vl",
        },
    ).raise_for_status()

    # 2. Upload exam PDF + get whitened preview + auto-split
    exam_pdf = tmp_path / "exam.pdf"
    _make_exam_pdf(exam_pdf)
    with exam_pdf.open("rb") as f:
        doc_resp = client.post(
            "/api/docs/upload",
            files={"file": ("exam.pdf", f, "application/pdf")},
            data={"subject_id": str(math_id)},
        )
    assert doc_resp.status_code == 200
    doc_id = doc_resp.json()["id"]
    assert doc_resp.json()["page_count"] == 2

    prev = client.get(f"/api/docs/{doc_id}/page/1?whiten=true")
    assert prev.status_code == 200
    assert prev.headers["content-type"] == "image/png"

    split = client.post(f"/api/docs/{doc_id}/page/1/auto-split")
    assert split.status_code == 200
    assert len(split.json()["blocks"]) >= 1

    # 3. Cross-page crop ingest (question from page 1 + answer from page 2 + auto AI analyze)
    m_resp = client.post(
        "/api/mistakes/from-crop",
        json={
            "doc_id": doc_id,
            "subject_id": math_id,
            "question_regions": [{"page": 0, "x0": 0.04, "y0": 0.05, "x1": 0.96, "y1": 0.25}],
            "answer_regions": [{"page": 1, "x0": 0.04, "y0": 0.05, "x1": 0.96, "y1": 0.25}],
            "error_reason": "思路卡壳",
            "whiten": True,
            "auto_analyze": True,
        },
    )
    assert m_resp.status_code == 200, m_resp.text
    m1 = m_resp.json()
    assert m1["question_img"]
    assert m1["answer_img"]
    assert m1["chapter"] == "极限与连续"
    assert "重要极限" in m1["tags"]
    assert "重要极限" in m1["ai_analysis"]

    # Confirm media endpoint serves crop image
    img_r = client.get(f"/media/{m1['question_img']}")
    assert img_r.status_code == 200

    # 4. Paste image ingest
    buf = io.BytesIO()
    Image.new("RGB", (300, 120), (240, 240, 240)).save(buf, format="PNG")
    paste_resp = client.post(
        "/api/mistakes/from-paste",
        files={"question_file": ("snap.png", buf.getvalue(), "image/png")},
        data={"subject_id": str(math_id), "chapter": "定积分", "tags": "分部积分"},
    )
    assert paste_resp.status_code == 200
    m2 = paste_resp.json()

    # 5. Follow-up AI chat
    chat_resp = client.post(
        f"/api/mistakes/{m1['id']}/ai-chat",
        json={"question": "可以用洛必达法则吗？", "attach_image": False},
    )
    assert chat_resp.status_code == 200
    detail = client.get(f"/api/mistakes/{m1['id']}").json()
    assert len(detail["messages"]) == 2

    # 6. Review queue & SM-2 rating
    due = client.get("/api/review/due").json()
    assert len(due) == 2
    rev = client.post(f"/api/review/{m1['id']}", json={"rating": "good"}).json()
    assert rev["repetitions"] == 1
    assert rev["interval_days"] == 1

    # 7. Export question paper PDF & answer paper PDF
    q_pdf_resp = client.post(
        "/api/export/paper",
        json={"mistake_ids": [m1["id"], m2["id"]], "kind": "questions", "title": "高数测试重做卷"},
    )
    assert q_pdf_resp.status_code == 200
    assert q_pdf_resp.headers["content-type"] == "application/pdf"
    with pymupdf.open(stream=q_pdf_resp.content, filetype="pdf") as out_q:
        assert len(out_q) >= 1
        assert "高数测试重做卷" in out_q[0].get_text("text")

    a_pdf_resp = client.post(
        "/api/export/paper",
        json={"mistake_ids": [m1["id"]], "kind": "answers", "title": "高数测试解析卷"},
    )
    assert a_pdf_resp.status_code == 200
    with pymupdf.open(stream=a_pdf_resp.content, filetype="pdf") as out_a:
        assert len(out_a) >= 1
        assert "高数测试解析卷" in out_a[0].get_text("text")


def test_remote_access_password_protection(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path / "secure_data", access_password="my-secret-pass")
    client = TestClient(app)

    # Status reports auth required and not authenticated
    st = client.get("/api/auth/status").json()
    assert st == {"auth_required": True, "authenticated": False}

    # Protected API blocked with 401
    assert client.get("/api/overview").status_code == 401

    # Wrong password rejected
    assert client.post("/api/auth/login", json={"password": "wrong"}).status_code == 401

    # Correct password sets cookie and unlocks API
    ok = client.post("/api/auth/login", json={"password": "my-secret-pass"})
    assert ok.status_code == 200
    assert client.get("/api/overview").status_code == 200
