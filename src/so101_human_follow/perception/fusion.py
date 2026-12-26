"""合并同时刻的独立检测结果，不把推测位置作为已核实的人脸。"""
from __future__ import annotations

from dataclasses import replace
import math

from .faces import _reliable_point
from .observation import PoseDetection

JOINT_NAMES = (
    "鼻尖", "左眼内角", "左眼", "左眼外角", "右眼内角", "右眼", "右眼外角",
    "左耳", "右耳", "左嘴角", "右嘴角", "左肩", "右肩", "左肘", "右肘",
    "左腕", "右腕", "左小指", "右小指", "左食指", "右食指", "左拇指", "右拇指",
    "左髋", "右髋", "左膝", "右膝", "左踝", "右踝", "左脚跟", "右脚跟", "左脚尖", "右脚尖",
)


def fuse_channels(count, body, hand, faces, head, min_visibility, failures, timestamp):
    landmarks, pose_features, pose_valid = body
    hand_points, label, hand_features, hand_valid = hand
    visible = tuple(i for i, p in enumerate(landmarks[:len(JOINT_NAMES)])
                    if _reliable_point(p, min_visibility) and math.isfinite(p.z))
    features = pose_features
    valid = pose_valid
    if hand_features is not None:
        features = replace(features, hand_roll=hand_features.hand_roll, hand_open=hand_features.hand_open)
        valid = valid | hand_valid
    pose_active = bool(valid & {"lift", "elbow"})
    hand_active = bool(valid & {"hand_roll", "hand_open"})
    if count > 1:
        features, valid, hand_points, label = None, frozenset(), (), None
        reason = "multiple people"
    elif pose_active and hand_active:
        reason = "pose + hand channels active"
    elif pose_active:
        reason = "pose channels active; hand held"
    elif hand_active:
        reason = "hand channels active; arm held"
    else:
        features = None
        if head.source == "ambiguous":
            reason = "ambiguous faces"
        elif head.source == "face":
            reason = "face verified; no body channels" if head.verified else "face detected; confirming"
        elif count:
            reason = "no reliable control channel"
        elif hand_points:
            reason = "hand detected; no reliable control channel"
        else:
            reason = "vision channels unavailable" if failures else "no person"
    # 躯干的水平位置只提示先往哪一边找，不能代表脸，也不能赋予姓名。
    hint = None
    if not faces and count == 1:
        for a, b in ((11, 12), (23, 24)):
            if a in visible and b in visible:
                hint = (landmarks[a].x + landmarks[b].x) / 2
                break
    return PoseDetection(features, landmarks, count, reason, hand_points, label, valid,
                         head.center, head.box, head.confidence, head.source, head.track_id,
                         head.verified, head.state, face_boxes=tuple(c.box for c in faces),
                         visible_joints=visible, failed_channels=failures,
                         search_hint_x=hint, captured_at=timestamp)
