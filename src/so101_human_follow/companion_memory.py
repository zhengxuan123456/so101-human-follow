"""Bounded, local preferences for the virtual companion. No dialogue or frame log."""
from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

SKILLS = {"wave": "挥手", "nod": "点头", "wiggle": "扭一扭", "stretch": "伸懒腰",
          "cute": "撒娇", "dance": "跳舞"}
PACE = {"quiet": "安静", "low": "少打扰", "normal": "自然", "high": "活泼"}
RESUME_PHRASES = {"继续陪我", "开启主动陪伴", "恢复主动陪伴", "开始主动陪伴", "退出安静模式", "正常互动"}


def clean_phrase(text):
    return re.sub(r"[\s。！!？，,？?：:]", "", text)


def defaults():
    return dict(version=1, nickname="", pace="normal", favorite="", avoid=[], greetings=0)


def _check(data):
    if (not isinstance(data, dict) or set(data) != set(defaults()) or data["version"] != 1
            or not isinstance(data["nickname"], str)
            or not re.fullmatch(r"[\u4e00-\u9fff]{0,8}", data["nickname"])
            or data["pace"] not in PACE or data["favorite"] not in ("", *SKILLS)
            or type(data["greetings"]) is not int or data["greetings"] < 0
            or not isinstance(data["avoid"], list) or len(data["avoid"]) > len(SKILLS)
            or any(k not in SKILLS for k in data["avoid"]) or data["favorite"] in data["avoid"]):
        raise ValueError("Invalid companion preferences")
    return data


class CompanionMemory:
    def __init__(self, path: Path | None):
        self.path = path
        self.data = defaults()
        self.error = ""
        self.readonly = False
        if path is not None and path.exists():
            try:
                if path.stat().st_size > 4096:
                    raise ValueError("Oversize memory")
                self.data = _check(json.loads(path.read_text(encoding="utf-8-sig")))
            except (OSError, ValueError, TypeError):
                self.readonly = True
                self.data["pace"] = "quiet"
                self.error = "本地记忆文件无法读取，原文件已保留。本次修改仅在内存生效。"

    def save(self, **changes):
        self.data = _check({**self.data, **changes})
        if self.path is None or self.readonly:
            return
        temp = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                             prefix=".companion-", suffix=".tmp", delete=False) as f:
                temp = Path(f.name)
                json.dump(self.data, f, ensure_ascii=False, indent=2)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp, self.path)
            self.error = ""
        except OSError:
            self.error = "本地记忆写入失败，本次修改仅在内存生效。"
        finally:
            if temp:
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass

    def summary(self):
        d = self.data
        parts = ["互动频率为" + PACE[d["pace"]]]
        if d["nickname"]:
            parts.insert(0, "你让我叫你" + d["nickname"])
        if d["favorite"]:
            parts.append("你喜欢我" + SKILLS[d["favorite"]])
        if d["avoid"]:
            parts.append("不主动做" + "、".join(SKILLS[k] for k in d["avoid"]))
        return "，".join(parts) + "。"

    def preference(self, text, last_skill):
        """Handle explicit, complete preference requests only, never a model's suggestions."""
        phrase = clean_phrase(text)
        if phrase in {"你记得什么", "你记住了什么", "你记得我吗", "我喜欢什么动作", "你还记得我吗",
                      "你记得我喜欢什么吗", "我的偏好", "查看记忆", "我叫什么", "我叫什么名字",
                      "你记得我叫什么吗", "你还记得我叫什么吗", "你还记得我叫什么名字吗"}:
            return self.summary()
        if phrase in {"别打扰我", "不要打扰我", "我在工作", "先安静一下", "安静模式", "安静一点",
                      "暂停主动陪伴", "停止主动陪伴", "关闭主动陪伴", "安静", "别说话了"}:
            self.save(pace="quiet")
            return "好，我会安静陪着你。说“继续陪我”就能恢复。"
        if phrase in RESUME_PHRASES:
            self.save(pace="normal")
            return "好呀，我会留意你的动作。"
        if phrase in {"少说话", "话少一点", "少打扰我", "我不喜欢你频繁说话", "少说点", "别太频繁打扰我"}:
            self.save(pace="low")
            return "记住了。我会少说话，给你多留一点安静的时间。"
        if phrase in {"多陪我聊天", "多跟我说说话", "多和我说话", "多和我互动", "活泼一点", "多陪陪我"}:
            self.save(pace="high")
            return "好呀，我会更主动一些。"
        alias = re.fullmatch(r"(?:以后叫我|请叫我|记住我叫|我的昵称是)([\u4e00-\u9fff]{1,8})", phrase)
        if alias:
            self.save(nickname=alias[1])
            return "好呀，" + alias[1] + "，我记住了。"
        if phrase in {"忘记我的昵称", "清除我的昵称"}:
            self.save(nickname="")
            return "已忘记你的昵称。"
        match = re.fullmatch(r"(?:请)?(?:记住)?(?:我)?(不喜欢|喜欢|最喜欢|别再|不要再|讨厌)(?:你)?"
                             r"(挥手|点头|扭一扭|伸懒腰|撒娇|跳舞|刚才那个动作|这个动作)(?:了)?", phrase)
        if not match:
            return None
        skill = next((key for key, label in SKILLS.items() if match[2] == label), last_skill)
        if not skill:
            return "你说的是哪个动作？可以说“我喜欢你挥手”。"
        avoid = set(self.data["avoid"])
        if match[1] in ("喜欢", "最喜欢"):
            self.save(favorite=skill, avoid=sorted(avoid - {skill}))
            extra = "跳舞仍会先征求你确认。" if skill == "dance" else ""
            return "记住了，你喜欢我" + SKILLS[skill] + "。" + extra
        favorite = self.data["favorite"]
        self.save(favorite="" if favorite == skill else favorite, avoid=sorted(avoid | {skill}))
        return "记住了，我不会再主动" + SKILLS[skill] + "。"
