from __future__ import annotations

import math

from ..pose_math import Landmark, PoseFeatures

from ..pose_math import extract_arm_feature_channels, extract_hand_feature_channels


def body_channels(pose_result, settings, aspect_ratio):
    count = len(pose_result.pose_landmarks)
    landmarks: tuple[Landmark, ...] = ()
    pose_features = PoseFeatures(pan=0.0, lift=0.0, elbow=0.0, center_x=0.5)
    pose_valid: frozenset[str] = frozenset()
    if count == 1:
        landmarks = tuple(
            Landmark(
                x=float(point.x),
                y=float(point.y),
                z=float(point.z or 0.0),
                visibility=float(point.visibility if point.visibility is not None else 1.0),
                presence=float(point.presence if point.presence is not None else 1.0),
            )
            for point in pose_result.pose_landmarks[0]
        )
        if len(landmarks) < 17:
            # 可见点仍可报告。短数组不能推算不存在的手腕、肘角或肩角。
            return landmarks, pose_features, pose_valid
        pose_features, pose_valid = extract_arm_feature_channels(
            landmarks,
            side=settings.side,
            min_visibility=settings.min_landmark_visibility,
            aspect_ratio=aspect_ratio,
        )

    return landmarks, pose_features, pose_valid


def hand_channels(hand_result, landmarks, settings, aspect_ratio):
    pose_for_hand = landmarks if len(landmarks) >= 17 else None
    if pose_for_hand is not None:
        wrist_index = 16 if settings.side == "right" else 15
        wrist = pose_for_hand[wrist_index]
        if (
            not all(math.isfinite(value) for value in (wrist.x, wrist.y, wrist.z))
            or min(wrist.visibility, wrist.presence) < settings.min_landmark_visibility
        ):
            pose_for_hand = None
    selected = select_hand(settings,
        hand_result,
        pose_for_hand,
        aspect_ratio,
    )
    if selected is None:
        hand_landmarks: tuple[Landmark, ...] = ()
        hand_label = None
        hand_features = None
        hand_valid = frozenset()
    else:
        hand_landmarks, hand_label = selected
        hand_features, hand_valid = extract_hand_feature_channels(
            hand_landmarks,
            min_visibility=0.0,
            aspect_ratio=aspect_ratio,
        )

    return hand_landmarks, hand_label, hand_features, hand_valid


def select_hand(
    settings,
    result,
    pose_landmarks: tuple[Landmark, ...] | None,
    aspect_ratio: float,
) -> tuple[tuple[Landmark, ...], str | None] | None:
    candidates: list[tuple[float, tuple[Landmark, ...], str | None]] = []
    for index, raw_hand in enumerate(result.hand_landmarks):
        hand = tuple(
            Landmark(
                x=float(point.x),
                y=float(point.y),
                z=float(point.z or 0.0),
                visibility=float(
                    point.visibility if getattr(point, "visibility", None) is not None else 1.0
                ),
                presence=float(
                    point.presence if getattr(point, "presence", None) is not None else 1.0
                ),
            )
            for point in raw_hand
        )
        if not hand:
            continue
        if pose_landmarks:
            wrist_index = 16 if settings.side == "right" else 15
            pose_wrist = pose_landmarks[wrist_index]
            distance = (
                ((hand[0].x - pose_wrist.x) * aspect_ratio) ** 2
                + (hand[0].y - pose_wrist.y) ** 2
            ) ** 0.5
        else:
            distance = 0.0
        label = None
        if index < len(result.handedness) and result.handedness[index]:
            category = result.handedness[index][0]
            label = category.category_name or category.display_name or None
        candidates.append((distance, hand, label))
    if not candidates:
        return None
    if pose_landmarks is None and len(candidates) != 1:
        return None
    distance, hand, label = min(candidates, key=lambda candidate: candidate[0])
    # With one hand candidate, accept it directly.  On an arm-mounted camera
    # the Pose wrist can drift far from the much more accurate Hand wrist;
    # rejecting that single hand disabled the gripper completely.
    if (
        pose_landmarks is not None
        and len(candidates) > 1
        and distance > settings.max_hand_wrist_distance
    ):
        return None
    return hand, label
