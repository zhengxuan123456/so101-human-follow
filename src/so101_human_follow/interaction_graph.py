"""Shared LangGraph routing for dialogue and autonomous companion decisions.

The graph chooses local/model routes and validates current requests. It never
dispatches a motion. Candidate plans, user text, JPEGs and callback closures stay
in a short-lived invocation registry, outside graph state and configuration.
There is no checkpointer and each invocation removes its private entry on exit.
"""
from __future__ import annotations

import logging
import math
import re
import threading
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, TypedDict

from .robot_trace import trace_event


LOGGER = logging.getLogger("so101_human_follow.decision")
_KINDS = frozenset({"text", "voice", "autonomous"})
_REASONS = frozenset({
    "companion_inactive", "user_priority", "agent_motion_active", "control_not_ready",
    "hand_priority", "stale_scene", "unsafe_proximity", "body_feedback_hold", "missing_session",
    "scene_changed", "scene_rejected", "no_candidate", "superseded", "ready",
})
_PROXIMITY = frozenset({"SAFE", "SLOW", "TOO_CLOSE", "UNKNOWN"})
_HEAD_STATES = frozenset({
    "located", "missing", "lost", "searching", "unknown", "face", "pose", "verified", "confirming", "unverified",
})
_BODY_STATES = frozenset({"idle", "commanded", "moving", "holding", "stalled", "fault", "held"})
_BEHAVIORS = frozenset({"attend", "greet", "listen", "curious", "stretch", "happy", "rest", "search"})


def _finite(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _safe_identifier(value: Any) -> int | str | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,96}", value):
        return value
    return None


def _scene_summary(scene: Mapping[str, Any] | None) -> dict[str, Any]:
    """Project only bounded, typed observation metadata into graph state."""
    if not isinstance(scene, Mapping):
        return {}
    summary: dict[str, Any] = {}
    for name in ("epoch", "camera_session", "companion_session", "target_id"):
        value = _safe_identifier(scene.get(name))
        if value is not None:
            summary[name] = value
    for name in ("companion_enabled", "autonomous", "user_pending", "hand_active", "control_ready", "language_motion_ready", "allow_search"):
        if type(scene.get(name)) is bool:
            summary[name] = scene[name]
    for name in ("observed_at", "frame_age_s"):
        if _finite(scene.get(name)):
            summary[name] = float(scene[name])
    for name, choices in (("proximity", _PROXIMITY), ("head_state", _HEAD_STATES)):
        value = scene.get(name)
        if isinstance(value, str) and value in choices:
            summary[name] = value
    feedback = scene.get("body_feedback")
    if isinstance(feedback, Mapping):
        value = feedback.get("state")
        if isinstance(value, str) and value in _BODY_STATES:
            summary["body_state"] = value
    return summary


class _GraphState(TypedDict, total=False):
    invocation_id: str
    event_id: str
    generation: int
    kind: str
    scene: dict[str, Any]
    prefer_model: bool
    model_available: bool
    candidate_present: bool
    candidate_kind: str
    action_count: int
    route: str
    status: str
    reason_code: str


@dataclass(frozen=True)
class DecisionResult:
    # A plan may contain a reply. Avoid accidental exposure from object reprs.
    value: Any = field(repr=False)
    route: str
    reason_code: str
    event_id: str
    generation: int
    backend: str


@dataclass(repr=False)
class _Invocation:
    current: Callable[[], bool]
    local: Callable[[], Any | None]
    model: Callable[[], Any | None] | None
    validate: Callable[[Any], Any] | None
    assess: Callable[[], str | None] | None
    candidate: Any = None
    result: Any = None


class UnifiedDecisionGraph:
    """One compiled, finite routing graph shared by voice/text/autonomous calls.

    User requests choose an explicit local plan before consulting a model.
    Autonomous callers may supply a completed background model candidate using
    ``prefer_model=True``; this class does not start background HTTP requests.
    Callers dispatch/apply the result outside the graph and must retain their
    final hardware/epoch checks.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._invocations: dict[str, _Invocation] = {}
        self.backend = "local_fallback"
        self._graph = self._build_graph()

    def _build_graph(self):
        try:
            from langgraph.graph import END, START, StateGraph
        except ImportError:
            trace_event(LOGGER, "decision.graph_fallback", reason_code="dependency_unavailable")
            return None
        graph = StateGraph(_GraphState)
        graph.add_node("assess_event", self._assess_event)
        graph.add_node("select_local", self._select_local)
        graph.add_node("select_model", self._select_model)
        graph.add_node("validate_result", self._validate_result)
        graph.add_edge(START, "assess_event")
        graph.add_conditional_edges("assess_event", self._route_assessed,
                                    {"local": "select_local", "model": "select_model", "end": END})
        graph.add_conditional_edges("select_local", self._route_candidate,
                                    {"model": "select_model", "validate": "validate_result", "end": END})
        graph.add_conditional_edges("select_model", self._route_model,
                                    {"validate": "validate_result", "end": END})
        graph.add_edge("validate_result", END)
        self.backend = "langgraph"
        # Compiling without a checkpointer prevents persistent/replayed plans.
        return graph.compile()

    def _entry(self, state: _GraphState) -> _Invocation:
        with self._lock:
            entry = self._invocations.get(state["invocation_id"])
        if entry is None:
            raise RuntimeError("Decision invocation is no longer active.")
        return entry

    @staticmethod
    def _event(state: _GraphState, node: str, *, outcome: str = "entered", error_type: str | None = None) -> None:
        trace_event(LOGGER, "decision.graph_node", event_id=state["event_id"], generation=state["generation"],
                    kind=state["kind"], node=node, route=state.get("route"), outcome=outcome,
                    reason_code=state.get("reason_code"), error_type=error_type)

    @staticmethod
    def _stale(entry: _Invocation) -> bool:
        return entry.current() is not True

    def _assess_event(self, state: _GraphState) -> dict:
        self._event(state, "assess_event")
        entry = self._entry(state)
        if self._stale(entry):
            return {"status": "cancelled", "reason_code": "superseded"}
        reason = entry.assess() if entry.assess is not None else None
        if self._stale(entry):
            return {"status": "cancelled", "reason_code": "superseded"}
        if reason:
            safe_reason = reason if isinstance(reason, str) and reason in _REASONS else "scene_rejected"
            return {"status": "rejected", "reason_code": safe_reason}
        return {"status": "assessed", "reason_code": ""}

    @staticmethod
    def _route_assessed(state: _GraphState) -> str:
        if state.get("reason_code"):
            return "end"
        return "model" if state["prefer_model"] and state["model_available"] else "local"

    def _select(self, state: _GraphState, *, model: bool) -> dict:
        node = "select_model" if model else "select_local"
        self._event(state, node)
        entry = self._entry(state)
        if self._stale(entry):
            return {"status": "cancelled", "reason_code": "superseded", "candidate_present": False}
        callback = entry.model if model else entry.local
        candidate = callback() if callback is not None else None
        if self._stale(entry):
            entry.candidate = None
            return {"status": "cancelled", "reason_code": "superseded", "candidate_present": False}
        entry.candidate = candidate
        metadata: dict[str, Any] = {}
        # No reply, arguments or arbitrary candidate data goes into graph state.
        if candidate is not None:
            from .agent_schema import InteractionPlan
            if isinstance(candidate, InteractionPlan):
                metadata = {"candidate_kind": "interaction", "action_count": len(candidate.actions)}
            elif isinstance(candidate, dict) and isinstance(candidate.get("behavior"), str) and candidate["behavior"] in _BEHAVIORS:
                metadata = {"candidate_kind": "behavior"}
            else:
                metadata = {"candidate_kind": "opaque"}
        present = candidate is not None
        return {"route": "cloud" if model else "local", "candidate_present": present,
                "status": "selected" if present else "empty", **metadata,
                "reason_code": "" if present or not model and entry.model is not None else "no_candidate"}

    def _select_local(self, state: _GraphState) -> dict:
        return self._select(state, model=False)

    def _select_model(self, state: _GraphState) -> dict:
        return self._select(state, model=True)

    @staticmethod
    def _route_candidate(state: _GraphState) -> str:
        if state.get("reason_code"):
            return "end"
        if state["candidate_present"]:
            return "validate"
        return "model" if state["model_available"] else "end"

    @staticmethod
    def _route_model(state: _GraphState) -> str:
        return "validate" if state.get("candidate_present") and not state.get("reason_code") else "end"

    def _validate_result(self, state: _GraphState) -> dict:
        self._event(state, "validate_result")
        entry = self._entry(state)
        if self._stale(entry):
            return {"status": "cancelled", "reason_code": "superseded"}
        result = entry.validate(entry.candidate) if entry.validate is not None else entry.candidate
        if self._stale(entry):
            return {"status": "cancelled", "reason_code": "superseded"}
        if result is None:
            return {"status": "rejected", "reason_code": "no_candidate"}
        entry.result = result
        return {"status": "ready", "reason_code": "ready"}

    def _invoke_fallback(self, state: _GraphState) -> _GraphState:
        """Same finite transitions when the optional LangGraph package is absent."""
        state.update(self._assess_event(state))
        route = self._route_assessed(state)
        if route == "local":
            state.update(self._select_local(state))
            route = self._route_candidate(state)
        if route == "model":
            state.update(self._select_model(state))
            route = self._route_model(state)
        if route == "validate":
            state.update(self._validate_result(state))
        return state

    def decide(
        self, *, kind: str, event_id: str, generation: int,
        is_current: Callable[[], bool], local_candidate: Callable[[], Any | None],
        model_candidate: Callable[[], Any | None] | None = None,
        validate: Callable[[Any], Any] | None = None,
        assess: Callable[[], str | None] | None = None,
        prefer_model: bool = False, scene: Mapping[str, Any] | None = None,
    ) -> DecisionResult:
        if not isinstance(kind, str) or kind not in _KINDS:
            raise ValueError("Unsupported decision input kind.")
        if not isinstance(event_id, str) or _safe_identifier(event_id) is None:
            raise ValueError("Decision event ID must be a bounded internal identifier.")
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
            raise ValueError("Decision generation must be a nonnegative integer.")
        if type(prefer_model) is not bool:
            raise ValueError("Decision routing preference must be a boolean.")
        if not callable(is_current) or not callable(local_candidate) or any(
            callback is not None and not callable(callback) for callback in (model_candidate, validate, assess)
        ):
            raise ValueError("Decision callbacks must be callable.")
        invocation_id = uuid.uuid4().hex
        entry = _Invocation(is_current, local_candidate, model_candidate, validate, assess)
        state: _GraphState = {
            "invocation_id": invocation_id, "event_id": event_id, "generation": generation, "kind": kind,
            "scene": _scene_summary(scene), "prefer_model": prefer_model,
            "model_available": model_candidate is not None, "candidate_present": False,
            "route": "", "status": "received", "reason_code": "",
        }
        with self._lock:
            if len(self._invocations) >= 32:
                raise RuntimeError("Decision graph is busy.")
            self._invocations[invocation_id] = entry
        try:
            state = self._graph.invoke(state, {"recursion_limit": 8}) if self._graph is not None else self._invoke_fallback(state)
            if self._stale(entry):
                state.update(status="cancelled", reason_code="superseded")
            ready = state.get("status") == "ready"
            self._event(state, "result", outcome="ready" if ready else state.get("status", "rejected"))
            return DecisionResult(entry.result if ready else None, state.get("route", ""),
                                  state.get("reason_code") or "no_candidate", event_id, generation, self.backend)
        except Exception as exc:
            # Callback/model failures may echo dialogue. Never log their message.
            self._event(state, "result", outcome="failed", error_type=type(exc).__name__)
            raise
        finally:
            with self._lock:
                self._invocations.pop(invocation_id, None)
