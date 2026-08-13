"""
astrbot_plugin_gptimg —— GPT 生图插件

功能：
- 手动 /画 <描述> 直接生图（支持 --尺寸 WxH 覆盖默认）
- AI 主动调用 draw_image 工具，在对话中按需生图
- 通过 OpenAI 兼容网关（Sub2API 等）调用 gpt-image-2 系列模型
- 生成进度提示、优雅错误处理、并发限流

依赖：httpx（见 requirements.txt）
"""

from __future__ import annotations

import asyncio
import base64
import re
import time
from pathlib import Path

import httpx

from astrbot.api import logger
from astrbot.api.event import filter, AstrMessageEvent, MessageChain
from astrbot.api.message_components import Image
from astrbot.api.star import Context, Star, StarTools

# ═══════════════════════════════════════
#  常量
# ═══════════════════════════════════════

SIZE_RE = re.compile(r"^\d{3,4}x\d{3,4}$")

# 最多同时 2 个生成任务，其余排队（gpt-image-2 单张约 1 分钟，避免打爆配额）
_SEMAPHORE = asyncio.Semaphore(2)


# ═══════════════════════════════════════
#  主插件
# ═══════════════════════════════════════

class Main(Star):
    """GPT 生图插件 —— Sub2API / OpenAI 兼容网关 → gpt-image-2。"""

    def __init__(self, context: Context, config: dict | None = None):
        super().__init__(context)
        self.config = config or {}

        # ── 持久化路径（重装插件不丢图）──
        data_root = Path(StarTools.get_data_dir("astrbot_plugin_gptimg"))
        self.image_dir = data_root / "images"
        self.image_dir.mkdir(parents=True, exist_ok=True)

    # ═══════════════════════════════════════
    #  配置辅助
    # ═══════════════════════════════════════

    def _cfg(self, key: str, default):
        try:
            v = self.config.get(key)
            return v if v not in (None, "") else default
        except Exception:
            return default

    @property
    def _api_base(self) -> str:
        return str(self._cfg("api_base", "http://192.168.1.254:8080/v1")).rstrip("/")

    @property
    def _api_key(self) -> str:
        return str(self._cfg("api_key", "")).strip()

    @property
    def _model(self) -> str:
        return str(self._cfg("model", "gpt-image-2")).strip()

    @property
    def _timeout(self) -> float:
        return max(60.0, float(self._cfg("timeout", 180)))

    # ═══════════════════════════════════════
    #  生图核心
    # ═══════════════════════════════════════

    def _validate_size(self, size: str) -> str:
        size = (size or "").strip().lower()
        if not SIZE_RE.match(size):
            raise ValueError(f"尺寸格式应为 WxH，如 1024x1024、1536x1024（收到: {size!r}）")
        return size

    async def _generate(self, prompt: str, size: str, quality: str) -> tuple[Path, float]:
        """调用网关生成图片，返回 (文件路径, 耗时秒)。"""
        if not self._api_key:
            raise RuntimeError("未配置 API Key，请在插件配置页填写 api_key")

        url = f"{self._api_base}/images/generations"
        payload: dict = {
            "model": self._model,
            "prompt": prompt,
            "n": 1,
            "size": size,
        }
        quality = (quality or "").strip().lower()
        if quality in ("low", "medium", "high"):
            payload["quality"] = quality

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        t0 = time.time()
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException:
            raise RuntimeError(f"生成超时（>{self._timeout}s）。gpt-image-2 较慢，可调大配置中的 timeout，或换小尺寸。")
        except httpx.HTTPError as e:
            raise RuntimeError(f"网络请求失败: {e}")

        if resp.status_code != 200:
            detail = ""
            try:
                detail = resp.json().get("error", {}).get("message", "") or resp.text[:200]
            except Exception:
                detail = resp.text[:200]
            hints = {
                401: "API Key 无效",
                403: "网关未开启图片生成权限（Sub2API: 分组设置 → allow_image_generation）",
                429: "触发配额/速率限制，稍后再试",
            }
            hint = hints.get(resp.status_code, "")
            raise RuntimeError(f"网关返回 {resp.status_code}: {detail} {hint}".strip())

        try:
            data = resp.json()
            b64 = data["data"][0]["b64_json"]
            raw = base64.b64decode(b64)
        except (KeyError, IndexError, ValueError) as e:
            raise RuntimeError(f"网关响应解析失败: {e}")

        fname = f"gptimg_{int(t0)}_{int(time.time() * 1000) % 100000}.png"
        path = self.image_dir / fname
        path.write_bytes(raw)
        return path, time.time() - t0

    # ═══════════════════════════════════════
    #  手动命令: /画 <描述> [--尺寸 1536x1024]
    # ═══════════════════════════════════════

    @filter.command("画", alias={"img", "生图", "draw", "gptimg"})
    async def draw_command(self, event: AstrMessageEvent, *, text: str = ""):
        """手动生图: /画 <描述> [--尺寸 1024x1024]"""
        text = (text or "").strip()
        if not text:
            yield event.plain_result("用法: /画 <描述> [--尺寸 1024x1024]\n例: /画 一只在月亮下抽烟的狐狸，赛博朋克风格")
            return

        size = str(self._cfg("size", "1024x1024"))
        quality = str(self._cfg("quality", "medium"))
        m = re.search(r"--(?:尺寸|size)\s+(\d{3,4}x\d{3,4})", text)
        if m:
            size = m.group(1)
            text = text.replace(m.group(0), "").strip()
        try:
            size = self._validate_size(size)
        except ValueError as e:
            yield event.plain_result(f"❌ {e}")
            return

        yield event.plain_result(f"🎨 正在生成：{text}\n（模型 {self._model}，约 1 分钟，请稍候…）")
        try:
            async with _SEMAPHORE:
                path, cost = await self._generate(text, size, quality)
        except RuntimeError as e:
            logger.error(f"[GPTIMG] 生成失败: {e}")
            yield event.plain_result(f"❌ 生成失败：{e}")
            return
        except Exception as e:
            logger.exception(f"[GPTIMG] 生成异常: {e}")
            yield event.plain_result(f"❌ 生成异常：{e}")
            return

        logger.info(f"[GPTIMG] 完成: {path.name} ({cost:.1f}s)")
        yield event.chain_result([Image(file=str(path))])

    # ═══════════════════════════════════════
    #  LLM 工具: AI 对话中主动生图
    # ═══════════════════════════════════════

    @filter.llm_tool(name="draw_image")
    async def draw_image(self, event: AstrMessageEvent, prompt: str, size: str = "1024x1024"):
        """根据用户需求生成一张图片。**先发完文字回复，再调用本工具。生成图片后直接发图，不要解释过程。**

        Args:
            prompt(string): 详细的中文画面描述，包含主体、场景、风格、光线、氛围。
            size(string): 可选，尺寸 WxH。默认 1024x1024。竖图用 1024x1536，横图用 1536x1024。
        """
        try:
            size = self._validate_size(size)
        except ValueError as e:
            yield f"[draw_image] 尺寸错误: {e}，使用默认 1024x1024。"
            size = "1024x1024"

        prompt = str(prompt or "").strip()
        if not prompt:
            yield "[draw_image] prompt 不能为空，请描述要画的内容。"
            return

        logger.info(f"[GPTIMG] AI 生图: {prompt[:80]}")
        try:
            async with _SEMAPHORE:
                path, cost = await self._generate(prompt, size, str(self._cfg("quality", "medium")))
        except RuntimeError as e:
            logger.error(f"[GPTIMG] AI 生图失败: {e}")
            yield f"[draw_image] 生成失败: {e}"
            return
        except Exception as e:
            logger.exception(f"[GPTIMG] AI 生图异常: {e}")
            yield f"[draw_image] 生成异常: {e}"
            return

        try:
            sent = await self._send_image(event, str(path))
        except Exception as e:
            logger.exception(f"[GPTIMG] 发送图片失败: {e}")
            yield f"[draw_image] 图片已生成但发送失败: {e}"
            return

        if sent:
            yield f"[draw_image] 已生成（{cost:.0f}s）"
        else:
            yield f"[draw_image] 已生成（{cost:.0f}s），但平台不支持直接发送图片，文件: {path}"

    async def _send_image(self, event: AstrMessageEvent, file_path: str) -> bool:
        """尽量以平台原生方式发送图片；QQ 尝试动画表情通道，失败回退普通图片。"""
        # QQ (OneBot): 尝试动画表情格式
        try:
            from astrbot.core.platform.sources.aiocqhttp.aiocqhttp_message_event import (
                AiocqhttpMessageEvent,
            )

            if isinstance(event, AiocqhttpMessageEvent):
                chain = MessageChain(chain=[Image(file=file_path)])
                obmsg = await event._parse_onebot_json(chain)
                obmsg[0]["data"]["summary"] = "[AI 生图]"
                await event.bot.send(event.message_obj.raw_message, obmsg)
                return True
        except Exception:
            pass
        # 通用回退
        await event.send(MessageChain([Image(file=str(file_path))]))
        return True
