"""Unit tests for MistakeDB, SM-2 spaced repetition, and multi-vendor AI client."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import httpx
from PIL import Image

from pdfwork.mistake.ai_client import AIClient, AIConfigStore
from pdfwork.mistake.db import MistakeDB
from pdfwork.mistake.srs import compute_next_review


def test_db_preseeded_subjects_crud_and_search(tmp_path: Path) -> None:
    db = MistakeDB(tmp_path)
    subjects = db.list_subjects()
    names = [s["name"] for s in subjects]
    assert names[:4] == ["高等数学", "线性代数", "英语", "电子专业课"]

    # Create & filter mistakes
    m1 = db.create_mistake(
        subject_id=subjects[0]["id"],
        chapter="中值定理",
        tags=["罗尔定理", "拉格朗日"],
        error_reason="思路卡壳",
        difficulty=4,
        question_text="设函数 f(x) 在 [a,b] 上连续",
    )
    m2 = db.create_mistake(
        subject_id=subjects[3]["id"],
        chapter="运放电路",
        tags=["虚短", "虚断"],
        error_reason="公式记混",
        question_text="求反相比例放大电路的输出电压",
    )

    assert len(db.list_mistakes()) == 2
    assert [m["id"] for m in db.list_mistakes(subject_id=subjects[0]["id"])] == [m1["id"]]
    assert [m["id"] for m in db.list_mistakes(query="虚短")] == [m2["id"]]
    assert [m["id"] for m in db.list_mistakes(error_reason="思路卡壳")] == [m1["id"]]

    overview = db.get_overview()
    assert overview["total_mistakes"] == 2
    assert overview["due_today"] == 2


def test_sm2_spaced_repetition_transitions() -> None:
    d0 = date(2026, 12, 9)

    r1 = compute_next_review(ease_factor=2.5, interval_days=0, repetitions=0, rating="good", today=d0)
    assert r1.repetitions == 1
    assert r1.interval_days == 1
    assert r1.due_date == "2026-12-10"
    assert r1.mastery == "learning"

    r2 = compute_next_review(
        ease_factor=r1.ease_factor, interval_days=r1.interval_days, repetitions=r1.repetitions, rating="good", today=d0
    )
    assert r2.repetitions == 2
    assert r2.interval_days == 6

    r3 = compute_next_review(
        ease_factor=r2.ease_factor, interval_days=r2.interval_days, repetitions=r2.repetitions, rating="good", today=d0
    )
    assert r3.repetitions == 3
    assert r3.interval_days >= 14
    assert r3.mastery == "mastered"

    # Forgetting resets streak and schedules tomorrow
    r_again = compute_next_review(
        ease_factor=r3.ease_factor, interval_days=r3.interval_days, repetitions=r3.repetitions, rating="again", today=d0
    )
    assert r_again.repetitions == 0
    assert r_again.interval_days == 1
    assert r_again.mastery == "learning"

    # Hard gently grows interval
    r_hard = compute_next_review(ease_factor=2.5, interval_days=1, repetitions=1, rating="hard", today=d0)
    assert r_hard.interval_days == 3


def test_ai_client_dual_slot_routing_openai_and_anthropic(tmp_path: Path) -> None:
    captured_requests: list[dict] = []

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append({"url": str(request.url), "body": body})
        if "/v1/messages" in str(request.url):
            return httpx.Response(
                200,
                json={"content": [{"type": "text", "text": "Anthropic 追问回答：$V_o = -\\frac{R_f}{R_1} V_i$"}]},
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                "### 1. 核心思路\n利用泰勒展开 $e^x = 1 + x + \\frac{x^2}{2}$。\n\n"
                                "```json\n{\"chapter\": \"泰勒公式\", \"tags\": [\"泰勒展开\", \"极限\"]}\n```"
                            )
                        }
                    }
                ]
            },
        )

    store = AIConfigStore(tmp_path)
    store.update_from_payload(
        {
            "providers": [
                {
                    "id": "vis_qwen",
                    "name": "Qwen-VL",
                    "protocol": "openai",
                    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                    "api_key": "sk-vision-secret-1234",
                    "model": "qwen-vl-max",
                    "supports_vision": True,
                },
                {
                    "id": "txt_claude",
                    "name": "Claude",
                    "protocol": "anthropic",
                    "base_url": "https://api.anthropic.com",
                    "api_key": "sk-ant-secret-5678",
                    "model": "claude-sonnet-4-20250514",
                    "supports_vision": True,
                },
            ],
            "vision_provider_id": "vis_qwen",
            "text_provider_id": "txt_claude",
        }
    )

    # Confirm masked key preservation when updating without re-entering raw key
    safe = store.to_safe_dict()
    assert "****" in safe["providers"][0]["api_key"]
    store.update_from_payload(safe)
    assert store.load().providers[0].api_key == "sk-vision-secret-1234"

    # Create a tiny sample question image
    crop_dir = tmp_path / "crops" / "sample"
    crop_dir.mkdir(parents=True)
    img_path = crop_dir / "question.png"
    Image.new("RGB", (60, 40), (255, 255, 255)).save(img_path)

    client = AIClient(store, transport=httpx.MockTransport(_mock_handler))
    mistake = {
        "subject_name": "高等数学",
        "chapter": "",
        "error_reason": "计算失误",
        "question_img": "crops/sample/question.png",
        "question_text": "求极限",
    }

    # Vision slot analyzes image + extracts suggested chapter/tags
    analysis = client.analyze_mistake(mistake, tmp_path)
    assert analysis["used_vision"] is True
    assert analysis["suggested_chapter"] == "泰勒公式"
    assert analysis["suggested_tags"] == ["泰勒展开", "极限"]
    assert "```json" not in analysis["analysis"]
    assert captured_requests[-1]["url"].endswith("/chat/completions")
    # Ensure base64 image was sent in OpenAI vision format
    user_parts = captured_requests[-1]["body"]["messages"][-1]["content"]
    assert any(p.get("type") == "image_url" for p in user_parts)

    # Text slot handles follow-up via Anthropic protocol
    follow = client.followup_chat(mistake, [], "为什么这里可以展开到二阶？", tmp_path, attach_image=False)
    assert follow["used_vision"] is False
    assert "Anthropic" in follow["reply"]
    assert captured_requests[-1]["url"].endswith("/v1/messages")
