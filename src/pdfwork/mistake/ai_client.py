"""Multi-vendor AI provider hub with Vision + Text dual-slot routing."""

from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx

Protocol = Literal["openai", "anthropic"]

PROVIDER_PRESETS: list[dict[str, Any]] = [
    {
        "preset_id": "qwen_vl",
        "name": "通义千问 Qwen-VL（看图推荐）",
        "protocol": "openai",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-vl-max",
        "supports_vision": True,
        "hint": "阿里云百炼 API Key，数学公式与电路图识别强",
    },
    {
        "preset_id": "deepseek_chat",
        "name": "DeepSeek-V3（文本推理推荐）",
        "protocol": "openai",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "supports_vision": False,
        "hint": "性价比极高，适合纯文本追问与英语长难句分析",
    },
    {
        "preset_id": "deepseek_r1",
        "name": "DeepSeek-R1（深度数学推导）",
        "protocol": "openai",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-reasoner",
        "supports_vision": False,
        "hint": "强推理模型，适合高数/线代压轴题推导",
    },
    {
        "preset_id": "glm_4v",
        "name": "智谱 GLM-4V-Plus（看图）",
        "protocol": "openai",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "model": "glm-4v-plus",
        "supports_vision": True,
        "hint": "智谱开放平台 API Key",
    },
    {
        "preset_id": "kimi_vision",
        "name": "月之暗面 Kimi（看图）",
        "protocol": "openai",
        "base_url": "https://api.moonshot.cn/v1",
        "model": "moonshot-v1-8k-vision-preview",
        "supports_vision": True,
        "hint": "Moonshot API Key",
    },
    {
        "preset_id": "siliconflow_vl",
        "name": "硅基流动 Qwen2.5-VL（看图）",
        "protocol": "openai",
        "base_url": "https://api.siliconflow.cn/v1",
        "model": "Qwen/Qwen2.5-VL-72B-Instruct",
        "supports_vision": True,
        "hint": "硅基流动聚合 API，可切换多种开源视觉/推理模型",
    },
    {
        "preset_id": "gemini_flash",
        "name": "Google Gemini 2.5 Flash（全能看图）",
        "protocol": "openai",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-2.5-flash",
        "supports_vision": True,
        "hint": "Google AI Studio API Key（OpenAI 兼容接口）",
    },
    {
        "preset_id": "openai_4o",
        "name": "OpenAI GPT-4o-mini（看图）",
        "protocol": "openai",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "supports_vision": True,
        "hint": "OpenAI 或兼容中转站地址",
    },
    {
        "preset_id": "claude_sonnet",
        "name": "Anthropic Claude（原生协议）",
        "protocol": "anthropic",
        "base_url": "https://api.anthropic.com",
        "model": "claude-sonnet-4-20250514",
        "supports_vision": True,
        "hint": "Anthropic 原生 /v1/messages 协议",
    },
    {
        "preset_id": "ollama_vision",
        "name": "本地 Ollama 视觉模型（免费离线）",
        "protocol": "openai",
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "qwen2.5vl:7b",
        "supports_vision": True,
        "hint": "本机或局域网 Ollama 服务，无需 API Key",
    },
    {
        "preset_id": "ollama_text",
        "name": "本地 Ollama 文本模型（免费离线）",
        "protocol": "openai",
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "deepseek-r1:8b",
        "supports_vision": False,
        "hint": "本机或局域网 Ollama 推理模型，无需 API Key",
    },
]

_META_BLOCK_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)


@dataclass(slots=True)
class ProviderProfile:
    id: str
    name: str
    protocol: Protocol = "openai"
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    supports_vision: bool = True
    timeout: float = 120.0


@dataclass(slots=True)
class AIConfig:
    providers: list[ProviderProfile] = field(default_factory=list)
    vision_provider_id: str = ""
    text_provider_id: str = ""


def _mask_secret(secret: str) -> str:
    s = secret.strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "*" * len(s)
    return f"{s[:4]}{'*' * min(12, len(s) - 8)}{s[-4:]}"


def _subject_system_prompt(subject_name: str) -> str:
    base = (
        "你是一位严谨、清晰、擅长考研与大学工科辅导的导师。"
        "请用简洁清晰的中文 Markdown 回复，所有数学公式、矩阵、电路表达式必须严格使用标准 LaTeX："
        "行内公式用 `$...$`，独立公式块用 `$$...$$`。\n"
    )
    if "数学" in subject_name or "高数" in subject_name or "线代" in subject_name:
        return (
            base
            + "请按以下结构输出：\n"
            "### 1. 题目转录（修正识别误差，完整给出公式）\n"
            "### 2. 核心思路与考点\n"
            "### 3. 分步严谨推导\n"
            "### 4. 易错点与避坑提醒\n"
        )
    if "英语" in subject_name:
        return (
            base
            + "请按以下结构输出：\n"
            "### 1. 题干与关键句解析（主谓宾与从句拆解）\n"
            "### 2. 核心词汇与固定搭配\n"
            "### 3. 正确选项与干扰项逐一排除\n"
            "### 4. 记忆要点\n"
        )
    if "电子" in subject_name or "电路" in subject_name or "信号" in subject_name:
        return (
            base
            + "请仔细观察图片中的电路图、器件型号、极性、参考方向、波形或逻辑真值表，按以下结构输出：\n"
            "### 1. 已知条件与电路/模型解读\n"
            "### 2. 核心定律与公式（KCL/KVL、小信号模型、传递函数、时序/逻辑等）\n"
            "### 3. 分步求解过程\n"
            "### 4. 工程与计算易错点\n"
        )
    return (
        base
        + "请按以下结构输出：\n"
        "### 1. 题目要点\n### 2. 核心考点\n### 3. 分步解析\n### 4. 易错提醒\n"
    )


class AIConfigStore:
    """Persist multi-vendor AI configuration locally in ``data/ai_config.json``."""

    def __init__(self, data_dir: Path) -> None:
        self.path = Path(data_dir) / "ai_config.json"

    def load(self) -> AIConfig:
        if not self.path.is_file():
            return AIConfig()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return AIConfig()

        providers: list[ProviderProfile] = []
        for p in raw.get("providers", []):
            if not isinstance(p, dict) or not p.get("id"):
                continue
            proto: Protocol = "anthropic" if p.get("protocol") == "anthropic" else "openai"
            providers.append(
                ProviderProfile(
                    id=str(p["id"]),
                    name=str(p.get("name") or p["id"]),
                    protocol=proto,
                    base_url=str(p.get("base_url") or "").strip(),
                    api_key=str(p.get("api_key") or "").strip(),
                    model=str(p.get("model") or "").strip(),
                    supports_vision=bool(p.get("supports_vision", True)),
                    timeout=float(p.get("timeout") or 120.0),
                )
            )

        return AIConfig(
            providers=providers,
            vision_provider_id=str(raw.get("vision_provider_id") or ""),
            text_provider_id=str(raw.get("text_provider_id") or ""),
        )

    def save(self, cfg: AIConfig) -> AIConfig:
        payload = {
            "providers": [asdict(p) for p in cfg.providers],
            "vision_provider_id": cfg.vision_provider_id,
            "text_provider_id": cfg.text_provider_id,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return cfg

    def update_from_payload(self, payload: dict[str, Any]) -> AIConfig:
        """Update config while preserving existing API keys when the UI sends a blank/masked key."""
        current = self.load()
        existing_keys = {p.id: p.api_key for p in current.providers}

        new_providers: list[ProviderProfile] = []
        for raw in payload.get("providers", []):
            pid = str(raw.get("id") or "").strip()
            if not pid:
                continue
            incoming_key = str(raw.get("api_key") or "").strip()
            clear_key = bool(raw.get("clear_api_key", False))
            if clear_key:
                final_key = ""
            elif not incoming_key or "****" in incoming_key:
                final_key = existing_keys.get(pid, "")
            else:
                final_key = incoming_key

            proto: Protocol = "anthropic" if raw.get("protocol") == "anthropic" else "openai"
            new_providers.append(
                ProviderProfile(
                    id=pid,
                    name=str(raw.get("name") or pid).strip(),
                    protocol=proto,
                    base_url=str(raw.get("base_url") or "").strip(),
                    api_key=final_key,
                    model=str(raw.get("model") or "").strip(),
                    supports_vision=bool(raw.get("supports_vision", True)),
                    timeout=max(10.0, min(600.0, float(raw.get("timeout") or 120.0))),
                )
            )

        valid_ids = {p.id for p in new_providers}
        vision_id = str(payload.get("vision_provider_id") or "")
        text_id = str(payload.get("text_provider_id") or "")
        if vision_id not in valid_ids:
            vision_id = next((p.id for p in new_providers if p.supports_vision), "")
        if text_id not in valid_ids:
            text_id = next((p.id for p in new_providers), "")

        return self.save(
            AIConfig(
                providers=new_providers,
                vision_provider_id=vision_id,
                text_provider_id=text_id,
            )
        )

    def to_safe_dict(self) -> dict[str, Any]:
        cfg = self.load()
        safe_providers = []
        for p in cfg.providers:
            d = asdict(p)
            d["has_api_key"] = bool(p.api_key)
            d["api_key"] = _mask_secret(p.api_key)
            safe_providers.append(d)
        return {
            "providers": safe_providers,
            "vision_provider_id": cfg.vision_provider_id,
            "text_provider_id": cfg.text_provider_id,
            "presets": PROVIDER_PRESETS,
        }


class AIClient:
    """Execute Vision & Text chat completions across OpenAI-compatible and Anthropic APIs."""

    def __init__(
        self,
        store: AIConfigStore,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.store = store
        self._transport = transport

    def _get_provider(self, provider_id: str) -> ProviderProfile | None:
        cfg = self.store.load()
        for p in cfg.providers:
            if p.id == provider_id:
                return p
        return None

    def resolve_provider(self, *, need_vision: bool) -> ProviderProfile:
        cfg = self.store.load()
        if not cfg.providers:
            raise RuntimeError("尚未配置任何 AI 模型，请先前往「AI 与设置」添加厂商 API 或本地 Ollama。")

        by_id = {p.id: p for p in cfg.providers}
        if need_vision:
            if cfg.vision_provider_id in by_id:
                return by_id[cfg.vision_provider_id]
            for p in cfg.providers:
                if p.supports_vision:
                    return p
            if cfg.text_provider_id in by_id:
                return by_id[cfg.text_provider_id]
            return cfg.providers[0]

        if cfg.text_provider_id in by_id:
            return by_id[cfg.text_provider_id]
        if cfg.vision_provider_id in by_id:
            return by_id[cfg.vision_provider_id]
        return cfg.providers[0]

    def _call_openai_compat(
        self,
        provider: ProviderProfile,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 2400,
    ) -> str:
        base = provider.base_url.rstrip("/")
        if not base:
            raise RuntimeError(f"模型 [{provider.name}] 未填写 Base URL")
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if provider.api_key:
            headers["Authorization"] = f"Bearer {provider.api_key}"

        body: dict[str, Any] = {
            "model": provider.model,
            "messages": messages,
            "max_tokens": max_tokens,
        }

        with httpx.Client(timeout=provider.timeout, transport=self._transport) as client:
            resp = client.post(url, headers=headers, json=body)
            if resp.status_code >= 400:
                detail = resp.text[:400]
                raise RuntimeError(f"AI 接口返回 HTTP {resp.status_code}: {detail}")
            data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"AI 接口未返回有效 choices: {str(data)[:300]}")
        msg = choices[0].get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        if reasoning and content:
            return f"<details><summary>思考过程</summary>\n\n{reasoning}\n\n</details>\n\n{content}"
        return str(content or reasoning).strip()

    def _call_anthropic(
        self,
        provider: ProviderProfile,
        system_prompt: str,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 2400,
    ) -> str:
        base = provider.base_url.rstrip("/") or "https://api.anthropic.com"
        url = base if base.endswith("/messages") else f"{base}/v1/messages"

        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        }
        if provider.api_key:
            headers["x-api-key"] = provider.api_key

        anth_messages: list[dict[str, Any]] = []
        for m in messages:
            if m["role"] == "system":
                continue
            content = m["content"]
            if isinstance(content, str):
                anth_messages.append({"role": m["role"], "content": content})
            else:
                blocks: list[dict[str, Any]] = []
                for part in content:
                    if part.get("type") == "text":
                        blocks.append({"type": "text", "text": part["text"]})
                    elif part.get("type") == "image_url":
                        data_url = part["image_url"]["url"]
                        if "," in data_url:
                            header, b64 = data_url.split(",", 1)
                            media_type = "image/png"
                            if "image/jpeg" in header:
                                media_type = "image/jpeg"
                            blocks.append(
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": media_type,
                                        "data": b64,
                                    },
                                }
                            )
                anth_messages.append({"role": m["role"], "content": blocks})

        body: dict[str, Any] = {
            "model": provider.model,
            "max_tokens": max_tokens,
            "messages": anth_messages,
        }
        if system_prompt:
            body["system"] = system_prompt

        with httpx.Client(timeout=provider.timeout, transport=self._transport) as client:
            resp = client.post(url, headers=headers, json=body)
            if resp.status_code >= 400:
                raise RuntimeError(f"Anthropic 接口返回 HTTP {resp.status_code}: {resp.text[:400]}")
            data = resp.json()

        texts = [
            blk.get("text", "")
            for blk in (data.get("content") or [])
            if isinstance(blk, dict) and blk.get("type") == "text"
        ]
        return "\n".join(t for t in texts if t).strip()

    def _dispatch(
        self,
        provider: ProviderProfile,
        system_prompt: str,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 2400,
    ) -> str:
        if provider.protocol == "anthropic":
            return self._call_anthropic(provider, system_prompt, messages, max_tokens=max_tokens)
        full_msgs = [{"role": "system", "content": system_prompt}, *messages] if system_prompt else messages
        return self._call_openai_compat(provider, full_msgs, max_tokens=max_tokens)

    @staticmethod
    def _img_to_data_url(path: Path) -> str:
        raw = path.read_bytes()
        b64 = base64.b64encode(raw).decode("ascii")
        mime = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        return f"data:{mime};base64,{b64}"

    def test_provider(self, provider_id: str) -> dict[str, Any]:
        provider = self._get_provider(provider_id)
        if provider is None:
            raise RuntimeError(f"找不到模型配置: {provider_id}")
        t0 = time.perf_counter()
        reply = self._dispatch(
            provider,
            "You are a concise connectivity probe.",
            [{"role": "user", "content": "请仅回复 OK"}],
            max_tokens=32,
        )
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "ok": True,
            "provider_id": provider.id,
            "model": provider.model,
            "elapsed_ms": elapsed_ms,
            "reply": reply[:120],
        }

    def analyze_mistake(
        self,
        mistake: dict[str, Any],
        data_dir: Path,
        *,
        include_answer_img: bool = True,
    ) -> dict[str, Any]:
        """Run subject-aware AI analysis on a mistake (sending white-bg images when vision is available)."""
        q_img_rel = mistake.get("question_img") or ""
        a_img_rel = mistake.get("answer_img") or ""
        q_img_path = (data_dir / q_img_rel) if q_img_rel else None
        a_img_path = (data_dir / a_img_rel) if (include_answer_img and a_img_rel) else None
        has_images = bool(q_img_path and q_img_path.is_file())

        provider = self.resolve_provider(need_vision=has_images)
        use_vision = has_images and provider.supports_vision
        subject_name = str(mistake.get("subject_name") or "")
        system_prompt = _subject_system_prompt(subject_name)

        user_instruction = (
            f"科目：{subject_name}\n"
            f"章节：{mistake.get('chapter') or '未填写'}\n"
            f"我的错因：{mistake.get('error_reason') or '未填写'}\n"
        )
        if mistake.get("question_text"):
            user_instruction += f"本地 OCR 参考文本（可能有公式误差，以图片为准）：\n{mistake['question_text']}\n"
        if mistake.get("answer_text"):
            user_instruction += f"原书参考答案文本：\n{mistake['answer_text']}\n"
        user_instruction += (
            "\n请在回答的最末尾附带一个简洁的 JSON 代码块（仅包含 chapter 与 tags 数组，2~4个精炼考点标签），格式如下：\n"
            "```json\n{\"chapter\": \"建议章节名\", \"tags\": [\"考点1\", \"考点2\"]}\n```"
        )

        if use_vision and q_img_path is not None:
            content_parts: list[dict[str, Any]] = [{"type": "text", "text": user_instruction}]
            content_parts.append(
                {"type": "image_url", "image_url": {"url": self._img_to_data_url(q_img_path)}}
            )
            if a_img_path is not None and a_img_path.is_file():
                content_parts.append({"type": "text", "text": "下图为原书参考答案/解析，请结合核对："})
                content_parts.append(
                    {"type": "image_url", "image_url": {"url": self._img_to_data_url(a_img_path)}}
                )
            user_msg: dict[str, Any] = {"role": "user", "content": content_parts}
        else:
            user_msg = {"role": "user", "content": user_instruction}

        raw_reply = self._dispatch(provider, system_prompt, [user_msg], max_tokens=3000)

        suggested_chapter = ""
        suggested_tags: list[str] = []
        clean_analysis = raw_reply
        match = _META_BLOCK_RE.search(raw_reply)
        if match:
            try:
                meta = json.loads(match.group(1))
                suggested_chapter = str(meta.get("chapter") or "").strip()
                raw_tags = meta.get("tags") or []
                if isinstance(raw_tags, list):
                    suggested_tags = [str(t).strip() for t in raw_tags if str(t).strip()][:5]
                clean_analysis = (raw_reply[: match.start()] + raw_reply[match.end() :]).strip()
            except Exception:
                pass

        return {
            "analysis": clean_analysis,
            "suggested_chapter": suggested_chapter,
            "suggested_tags": suggested_tags,
            "model_used": f"{provider.name} ({provider.model})",
            "used_vision": use_vision,
        }

    def followup_chat(
        self,
        mistake: dict[str, Any],
        history: list[dict[str, Any]],
        user_question: str,
        data_dir: Path,
        *,
        attach_image: bool = False,
    ) -> dict[str, Any]:
        """Answer a follow-up question on a specific mistake using text (or vision) slot."""
        q_img_rel = mistake.get("question_img") or ""
        q_img_path = (data_dir / q_img_rel) if q_img_rel else None
        want_vision = bool(attach_image and q_img_path and q_img_path.is_file())

        provider = self.resolve_provider(need_vision=want_vision)
        use_vision = want_vision and provider.supports_vision
        subject_name = str(mistake.get("subject_name") or "")

        system_prompt = (
            f"你是一位专注 {subject_name} 的耐心理科/考研辅导老师，正在针对一道错题解答学生追问。"
            "所有数学与电路公式请严格使用 `$...$` 与 `$$...$$` LaTeX 格式，直奔关键点回答。"
        )

        context_text = (
            f"【错题背景】科目：{subject_name} | 章节：{mistake.get('chapter') or '未填'}\n"
            f"题干文本：{mistake.get('question_text') or '（见题目图片）'}\n"
        )
        if mistake.get("ai_analysis"):
            context_text += f"\n【已有解析】\n{mistake['ai_analysis'][:2500]}\n"
        if mistake.get("user_note"):
            context_text += f"\n【学生笔记】\n{mistake['user_note']}\n"

        messages: list[dict[str, Any]] = [{"role": "user", "content": context_text}]
        messages.append({"role": "assistant", "content": "好的，我已了解这道错题的背景，请提问。"})

        # Include recent 8 turns of conversation history
        for h in history[-16:]:
            if h["role"] in ("user", "assistant"):
                messages.append({"role": h["role"], "content": h["content"]})

        if use_vision and q_img_path is not None:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_question},
                        {"type": "image_url", "image_url": {"url": self._img_to_data_url(q_img_path)}},
                    ],
                }
            )
        else:
            messages.append({"role": "user", "content": user_question})

        reply = self._dispatch(provider, system_prompt, messages, max_tokens=2000)
        return {
            "reply": reply,
            "model_used": f"{provider.name} ({provider.model})",
            "used_vision": use_vision,
        }
