"""Context-aware Japanese script guard using tiered soft logit_bias.

Suppresses accidental Hangul, non-JIS Simplified/Traditional Chinese characters,
and CN-only lexical leaks on opted-in Japanese model aliases while preserving
legitimate foreign-language output whenever the user or tool context asks for or
contains those scripts.
"""
from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path
import re

# Simplified Chinese characters that happen to exist in CP932 (JIS Level 2 archaic
# variants) and therefore slip past a pure cp932 check, yet leak as Simplified CN.
EXTRA_CN_SIMP = frozenset("个决况凉冲哦并从")

# Rare legitimate Japanese kanji outside CP932 (JIS X 0213 / Joyo 2010 / proper nouns).
JP_WHITELIST = frozenset("剝頰塡𠮟髙﨑𠮷")

# Explicit language-request keywords (matched ONLY against user messages so that
# system prompts like "中国語を混ぜないで" or English code/tool output containing
# "simplified" do not disable the guard).
KR_KEYWORDS = re.compile(r"韓国語|ハングル|朝鮮語|한국|korean|hangul", re.I)
CN_KEYWORDS = re.compile(
    r"中国語|簡体字|繁体字|中文|北京語|普通話|ピンイン|拼音|chinese|mandarin|simplified\s+chinese",
    re.I,
)


def is_hangul(ch: str) -> bool:
    o = ord(ch)
    return (
        0xAC00 <= o <= 0xD7AF
        or 0x1100 <= o <= 0x11FF
        or 0x3130 <= o <= 0x318F
        or 0xA960 <= o <= 0xA97F
        or 0xD7B0 <= o <= 0xD7FF
    )


def is_cjk(ch: str) -> bool:
    o = ord(ch)
    return (
        0x4E00 <= o <= 0x9FFF
        or 0x3400 <= o <= 0x4DBF
        or 0xF900 <= o <= 0xFAFF
        or 0x20000 <= o <= 0x2FA1F
    )


@lru_cache(maxsize=8192)
def is_cp932(ch: str) -> bool:
    try:
        ch.encode("cp932")
        return True
    except UnicodeEncodeError:
        return False


def _has_hangul(text: str) -> bool:
    for ch in text:
        if ord(ch) >= 0x1100 and is_hangul(ch):
            return True
    return False


def _has_non_jp_cjk(text: str) -> bool:
    for ch in text:
        if ch in EXTRA_CN_SIMP:
            return True
        if ord(ch) >= 0x3400 and is_cjk(ch) and ch not in JP_WHITELIST and not is_cp932(ch):
            return True
    return False


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
                else:
                    sub = item.get("content")
                    if isinstance(sub, str):
                        parts.append(sub)
        return "\n".join(parts)
    return ""


def extract_texts(messages) -> tuple[str, str]:
    """Return (non_assistant_text, user_only_text) from normalized messages.

    Assistant turns are intentionally excluded so an accidental model leak in
    conversation history never disables the guard on subsequent turns.
    """
    if not isinstance(messages, list):
        return "", ""
    all_parts: list[str] = []
    user_parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role not in ("user", "system", "tool"):
            continue
        txt = _content_text(msg.get("content"))
        if not txt:
            continue
        all_parts.append(txt)
        if role == "user":
            user_parts.append(txt)
    return "\n".join(all_parts), "\n".join(user_parts)


def _valid_weight(val, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not -100 <= val <= 100:
        raise ValueError(f"ja_script_guard.weights.{name} must be a finite number in [-100, 100], got {val!r}")
    return float(val)


def _valid_ids(raw, name: str) -> list[int]:
    if not isinstance(raw, list):
        raise ValueError(f"ja_script_guard bias file field {name!r} must be a list of token IDs")
    out: list[int] = []
    for tid in raw:
        if isinstance(tid, bool) or not isinstance(tid, int) or tid < 0:
            raise ValueError(f"ja_script_guard bias file field {name!r} contains invalid token ID {tid!r}")
        out.append(tid)
    return out


class JaScriptGuard:
    """Prebuilt 3-tier soft logit_bias guard with input-aware foreign-script bypass."""

    def __init__(
        self,
        models: set[str],
        tier1_hangul_ids: list[int],
        tier2_nonjis_cjk_ids: list[int],
        tier3_cn_curated_ids: list[int],
        w_hangul: float = -5.0,
        w_nonjis_cn: float = -4.5,
        w_cn_curated: float = -3.0,
    ) -> None:
        self.models = frozenset(models)
        self.counts = {
            "hangul": len(tier1_hangul_ids),
            "nonjis_cn": len(tier2_nonjis_cjk_ids),
            "cn_curated": len(tier3_cn_curated_ids),
        }
        self.weights = {
            "hangul": w_hangul,
            "nonjis_cn": w_nonjis_cn,
            "cn_curated": w_cn_curated,
        }

        # Prebuild the 3 possible bias dicts once at startup so serve/logit_bias.py
        # hits its identity/JSON cache on every guarded request (and verify.cpp skips
        # redundant GPU host->device uploads).
        self.bias_kr_only = self._build(tier1_hangul_ids, [], [], w_hangul, w_nonjis_cn, w_cn_curated)
        self.bias_cn_only = self._build([], tier2_nonjis_cjk_ids, tier3_cn_curated_ids, w_hangul, w_nonjis_cn, w_cn_curated)
        self.bias_both = self._build(
            tier1_hangul_ids, tier2_nonjis_cjk_ids, tier3_cn_curated_ids, w_hangul, w_nonjis_cn, w_cn_curated
        )

    @staticmethod
    def _build(
        t1: list[int],
        t2: list[int],
        t3: list[int],
        w1: float,
        w2: float,
        w3: float,
    ) -> dict[str, float]:
        out: dict[str, float] = {}
        # Lower priority first so higher-priority tiers win if ever overlapping.
        if w3 != 0.0:
            for tid in t3:
                out[str(tid)] = w3
        if w2 != 0.0:
            for tid in t2:
                out[str(tid)] = w2
        if w1 != 0.0:
            for tid in t1:
                out[str(tid)] = w1
        return out

    @classmethod
    def from_config(cls, cfg_block, config_dir: Path | None = None) -> "JaScriptGuard | None":
        if cfg_block is None:
            return None
        if not isinstance(cfg_block, dict):
            raise ValueError(f"ja_script_guard must be an object, not {type(cfg_block).__name__}")
        if cfg_block.get("enabled") is False:
            return None

        raw_models = cfg_block.get("models")
        if isinstance(raw_models, str):
            raw_models = [x.strip() for x in raw_models.split(",") if x.strip()]
        if not isinstance(raw_models, list) or not raw_models or not all(isinstance(x, str) and x.strip() for x in raw_models):
            raise ValueError("ja_script_guard.models must be a non-empty list of model names")
        models = {x.strip() for x in raw_models}

        raw_path = cfg_block.get("bias_file")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("ja_script_guard.bias_file must be a path to bias_tiers.json")
        bias_path = Path(raw_path)
        if not bias_path.is_absolute() and config_dir is not None:
            bias_path = (config_dir / bias_path).resolve()
        if not bias_path.is_file():
            raise ValueError(f"ja_script_guard.bias_file not found: {bias_path}")

        data = json.loads(bias_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"ja_script_guard.bias_file must contain a JSON object: {bias_path}")

        t1 = _valid_ids(data.get("tier1_hangul_ids", []), "tier1_hangul_ids")
        t2 = _valid_ids(data.get("tier2_nonjis_cjk_ids", []), "tier2_nonjis_cjk_ids")
        t3 = _valid_ids(data.get("tier3_cn_curated_ids", []), "tier3_cn_curated_ids")

        weights = cfg_block.get("weights") or {}
        if not isinstance(weights, dict):
            raise ValueError("ja_script_guard.weights must be an object")
        w_kr = _valid_weight(weights.get("hangul", -5.0), "hangul")
        w_cn = _valid_weight(weights.get("nonjis_cn", -4.5), "nonjis_cn")
        w_cur = _valid_weight(weights.get("cn_curated", -3.0), "cn_curated")

        return cls(models, t1, t2, t3, w_kr, w_cn, w_cur)

    def select_bias(self, model_name, messages, existing_bias) -> tuple[dict[str, float] | None, str]:
        if existing_bias:
            return None, "client_bias"
        if not isinstance(model_name, str) or model_name.strip() not in self.models:
            return None, "model_unmatched"

        all_text, user_text = extract_texts(messages)
        need_kr = _has_hangul(all_text) or bool(KR_KEYWORDS.search(user_text))
        need_cn = _has_non_jp_cjk(all_text) or bool(CN_KEYWORDS.search(user_text))

        if need_kr and need_cn:
            return None, "bypass_both"
        if need_kr:
            return (self.bias_cn_only or None), "bypass_kr"
        if need_cn:
            return (self.bias_kr_only or None), "bypass_cn"
        return (self.bias_both or None), "guard_both"

    def apply(self, req: dict, messages) -> dict:
        if not isinstance(req, dict):
            return req
        bias, _mode = self.select_bias(req.get("model"), messages, req.get("logit_bias"))
        if not bias:
            return req
        return {**req, "logit_bias": bias}

    def summary(self) -> str:
        models_s = ", ".join(sorted(self.models))
        return (
            f"models=[{models_s}] "
            f"(hangul={self.counts['hangul']}@{self.weights['hangul']:g}, "
            f"nonjis_cn={self.counts['nonjis_cn']}@{self.weights['nonjis_cn']:g}, "
            f"cn_curated={self.counts['cn_curated']}@{self.weights['cn_curated']:g}, "
            f"total={len(self.bias_both)})"
        )
