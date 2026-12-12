"""Perception events select semantic skills; the existing executor owns motion.

The layering follows the public YareLampGo motion/composed-skill documentation.
This module defines SO-101-specific orchestration; it imports no foreign joint
trajectories, hardware driver or GPL implementation.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class CompanionSkill:
    skill_id: str
    label: str
    category: str

    def actions(self) -> list[dict]:
        # The local-only flag selects coordinated shoulder/elbow choreography.
        # It is not part of the model-facing schema. The engine still applies
        # the session's original pose envelope before scheduling these frames.
        return [{"name": "perform_response_gesture", "arguments": {
            "category": self.category, "speed": "slow", "amplitude": 0.6,
            "_companion": True,
        }}]


SKILLS = {
    "first_seen": CompanionSkill("first_seen", "看到你了", "neutral"),
    "reacquired": CompanionSkill("reacquired", "又找到你了", "happy"),
    "idle_curiosity": CompanionSkill("idle_curiosity", "好奇地回应", "curious"),
    "idle_stretch": CompanionSkill("idle_stretch", "舒展身体，继续陪伴", "neutral"),
    "idle_playful": CompanionSkill("idle_playful", "轻快地回应你", "happy"),
}
_IDLE_SKILLS = ("idle_curiosity", "idle_stretch", "idle_playful")
_ISSUE_COOLDOWN_S = 2.0
_HAND_QUIET_S = 1.0


class CompanionSkillSelector:
    """Pick one short response at a time; user hands and speech take priority."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._target = None
        self._stable_at = None
        self._last_seen = None
        self._last_issued = None
        self._hand_at = None
        self._greeted = False
        self._reacquired = False
        self._idle_index = 0
        self._last_category = None
        self._last_selection = None

    def rejected(self, skill: CompanionSkill) -> None:
        """Roll back an immediately rejected request; retain its retry cooldown.

        The engine calls this synchronously when plan validation/dispatch fails.
        A failed first greeting must not turn into a successful idle response,
        and an impossible pose must not be retried on every video frame.
        """
        selection = self._last_selection
        if selection is None or selection[0] is not skill or selection[1] != self._last_issued:
            return
        self._greeted, self._reacquired, self._idle_index, self._last_category = selection[2]
        self._last_selection = None

    def choose(self, now: float, *, target_id, eligible: bool, hand_active: bool = False,
               can_issue: bool = True) -> CompanionSkill | None:
        if not isinstance(now, (int, float)) or isinstance(now, bool) or not math.isfinite(now):
            return None
        if not eligible or target_id is None:
            self._target = None
            self._stable_at = None
            return None
        gap = math.inf if self._last_seen is None else now - self._last_seen
        if target_id != self._target:
            self._target, self._stable_at = target_id, now
            self._reacquired = self._greeted and gap >= 2.0
        self._last_seen = now
        if hand_active:
            self._hand_at = now
            return None
        if not can_issue:
            return None
        if now - self._stable_at < 1.0 or self._hand_at is not None and now - self._hand_at < _HAND_QUIET_S:
            return None
        if self._last_issued is not None and now - self._last_issued < _ISSUE_COOLDOWN_S:
            return None
        previous = (self._greeted, self._reacquired, self._idle_index, self._last_category)
        if not self._greeted:
            skill = SKILLS["first_seen"]
        elif self._reacquired:
            skill = SKILLS["reacquired"]
        else:
            for _ in _IDLE_SKILLS:
                skill = SKILLS[_IDLE_SKILLS[self._idle_index]]
                self._idle_index = (self._idle_index + 1) % len(_IDLE_SKILLS)
                if skill.category != self._last_category:
                    break
        self._greeted = True
        self._reacquired = False
        self._last_issued = now
        self._last_category = skill.category
        self._last_selection = (skill, now, previous)
        return skill
