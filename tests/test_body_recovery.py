import copy
import unittest

from so101_human_follow.body_recovery import BODY, BodyRecovery


def observation(positions, goals, now):
    raw = {j: int(round((positions[j] + 100) * 100)) for j in BODY}
    return {"positions": dict(positions), "raw_positions": raw,
        "raw_limits": {j: (0, 20000) for j in BODY}, "clipped_joints": (),
        "motor_feedback": {j: {"goal_position": goals[j], "goal_raw": int(round((goals[j] + 100) * 100)),
            "present_raw": raw[j], "position_resolution": .01, "read_at": now,
            "torque_enabled": True, "moving": False} for j in BODY},
        "motor_diagnostics": {j: {"status_raw": 0, "read_at": now} for j in BODY}}


class BodyRecoveryTest(unittest.TestCase):
    def run_check(self, *, freeze=None, freeze_return=False, alter=None):
        p, goals = dict.fromkeys(BODY, 0.), dict.fromkeys(BODY, 0.)
        c = BodyRecovery({j: (-10, 10) for j in BODY})
        self.assertTrue(c.start(observation(p, goals, 0), 0))
        writes = []
        for k in range(1, 90):
            now = k * .1
            o = observation(p, goals, now)
            if alter: alter(o, c, k)
            targets = c.update(o, now)
            if targets:
                for j in BODY:
                    self.assertLessEqual(abs(targets[j] - p[j]), 3.0 + 1e-8)
                    self.assertLessEqual(abs(targets[j]), 3.0 + 1e-8)
                if c.phase != "holding":
                    self.assertAlmostEqual(1.05 * targets[BODY[0]] + 1.02 * targets[BODY[1]], 0., places=7)
                writes.append((now, c.phase, dict(targets)))
                self.assertTrue(c.acknowledge_write(targets, completed_at=now))
                goals.update(targets)
                for j in BODY:
                    if j != freeze and not (freeze_return and c.phase in {"returning", "holding", "verifying_hold"}):
                        p[j] = targets[j]
            if not c.active: break
        return c, writes

    def test_both_axes_must_move_outward_return_and_verify_hardware_hold(self):
        c, writes = self.run_check()
        self.assertEqual(c.state, "complete", c.reason)
        self.assertEqual(c.verified_joints, BODY)
        self.assertTrue(any(phase == "returning" for _, phase, _ in writes))
        self.assertEqual(writes[-1][1], "holding")

    def test_locked_axis_never_recovers_or_expands_probe(self):
        for j in BODY:
            c, writes = self.run_check(freeze=j)
            self.assertEqual(c.state, "failed")
            self.assertFalse(c.verified_joints)
            self.assertLessEqual(max(abs(w[j]) for _, _, w in writes), 3.0)

    def test_unchanged_return_encoder_cannot_pass_on_same_image_or_final_goal(self):
        c, _ = self.run_check(freeze_return=True)
        self.assertEqual(c.state, "failed")
        self.assertFalse(c.verified_joints)

    def test_missing_status_disabled_torque_stale_and_wrong_goal_are_rejected(self):
        for key in ("status", "torque", "stale", "raw", "goal"):
            def alter(o, _c, k):
                if k != 2: return
                if key == "status": o["motor_diagnostics"][BODY[0]]["status_raw"] = None
                if key == "torque": o["motor_feedback"][BODY[0]]["torque_enabled"] = False
                if key == "stale": o["motor_feedback"][BODY[0]]["read_at"] -= .3
                if key == "raw": o["motor_feedback"][BODY[0]]["present_raw"] += 1
                if key == "goal": o["motor_feedback"][BODY[0]]["goal_position"] += 1
            with self.subTest(key=key):
                c, _ = self.run_check(alter=alter)
                self.assertEqual(c.state, "failed")
                self.assertFalse(c.verified_joints)

    def test_an_sdk_write_alone_cannot_complete_recovery(self):
        p = dict.fromkeys(BODY, 0.)
        c = BodyRecovery({j: (-10, 10) for j in BODY})
        self.assertTrue(c.start(observation(p, p, 0), 0))
        target = c.update(observation(p, p, .1), .1)
        self.assertTrue(c.acknowledge_write(target, completed_at=.1))
        self.assertFalse(c.verified_joints)
        self.assertEqual(c.state, "running")
        c.cancel("STOP")
        self.assertEqual(c.update(observation(p, target, .2), .2), {})
        self.assertFalse(c.verified_joints)

    def test_feedback_captured_before_write_completion_is_never_reused(self):
        p = dict.fromkeys(BODY, 0.)
        c = BodyRecovery({j: (-10, 10) for j in BODY})
        self.assertTrue(c.start(observation(p, p, 0), 0))
        goal = c.update(observation(p, p, .1), .1)
        self.assertTrue(c.acknowledge_write(goal, completed_at=.15))
        old = observation(goal, goal, .12)
        self.assertEqual(c.update(old, .2), {})
        self.assertEqual(c.state, "failed")
        self.assertFalse(c.verified_joints)

    def test_final_hold_requires_multiple_fresh_stable_samples(self):
        p, goals = dict.fromkeys(BODY, 0.), dict.fromkeys(BODY, 0.)
        c = BodyRecovery({j: (-10, 10) for j in BODY})
        self.assertTrue(c.start(observation(p, goals, 0), 0))
        hold_at = None
        for k in range(1, 80):
            t = k * .1
            targets = c.update(observation(p, goals, t), t)
            if targets:
                hold = c.phase == "holding"
                c.acknowledge_write(targets, completed_at=t)
                p.update(targets); goals.update(targets)
                if hold:
                    hold_at = t
                    break
        self.assertIsNotNone(hold_at)
        c.update(observation(p, goals, hold_at + .1), hold_at + .1)
        self.assertEqual(c.state, "running")
        c.update(observation(p, goals, hold_at + .2), hold_at + .2)
        self.assertEqual(c.state, "running")
        c.update(observation(p, goals, hold_at + .3), hold_at + .3)
        self.assertEqual(c.state, "complete")

    def test_real_id2_id3_integer_quantization_round_trip_in_both_directions_and_drive_modes(self):
        # The installed LeRobot RANGE_M100_100 inverse uses int(...), not
        # rounding. Reserve one raw tick before applying its 3-unit hard cap.
        ranges = {BODY[0]: (1520, 3918), BODY[1]: (954, 3171)}
        for drive in (False, True):
            for direction in (-1, 1):
                with self.subTest(drive=drive, direction=direction):
                    def normalized(j, raw):
                        low, high = ranges[j]
                        value = (raw - low) / (high - low) * 200 - 100
                        return -value if drive else value
                    def encoded(j, value):
                        low, high = ranges[j]
                        value = -value if drive else value
                        return int((value + 100) / 200 * (high - low) + low)
                    raw = {j: (sum(ranges[j]) // 2) for j in BODY}
                    raw_goals = dict(raw)
                    origin = {j: normalized(j, raw[j]) for j in BODY}
                    bounds = {j: (origin[j] - 10, origin[j] + 10) for j in BODY}
                    bounds[BODY[0]] = ((origin[BODY[0]] - .6, origin[BODY[0]] + 10)
                        if direction > 0 else (origin[BODY[0]] - 10, origin[BODY[0]] + .6))
                    def sample(t):
                        p = {j: normalized(j, raw[j]) for j in BODY}
                        value = observation(p, {j: normalized(j, raw_goals[j]) for j in BODY}, t)
                        value.update(raw_positions=dict(raw), raw_limits=ranges)
                        for j in BODY:
                            value["motor_feedback"][j].update(present_raw=raw[j], goal_raw=raw_goals[j],
                                position_resolution=200 / (ranges[j][1] - ranges[j][0]))
                        return value
                    c = BodyRecovery(bounds)
                    self.assertTrue(c.start(sample(0), 0))
                    self.assertEqual(c.direction, direction)
                    for j in BODY:
                        self.assertLessEqual(abs(c.endpoint[j] - origin[j]), c._lead[j] + 1e-8)
                    for k in range(1, 90):
                        t = k * .1
                        target = c.update(sample(t), t)
                        if target:
                            for j in BODY:
                                next_raw = encoded(j, target[j])
                                self.assertLessEqual(abs(normalized(j, next_raw) - normalized(j, raw[j])), 3 + 1e-8)
                                self.assertLessEqual(abs(target[j] - normalized(j, raw[j])), c._lead[j] + 1e-8)
                                raw_goals[j] = next_raw
                            self.assertTrue(c.acknowledge_write(target, completed_at=t))
                            raw.update(raw_goals)
                        if not c.active:
                            break
                    self.assertEqual(c.state, "complete", c.reason)
                    for j in BODY:
                        self.assertGreaterEqual(abs(c.peak[j] - origin[j]), c._minimum[j] - 1e-8)
                        self.assertGreaterEqual(abs(c.peak[j] - normalized(j, raw[j])), c._minimum[j] - 1e-8)

    def test_truncated_three_unit_goal_really_exceeds_raw_lead_without_tick_reserve(self):
        for low, high in ((1520, 3918), (954, 3171)):
            raw = (low + high) // 2
            p = (raw - low) / (high - low) * 200 - 100
            resolution = 200 / (high - low)
            naive_raw = int((p - 3 + 100) / 200 * (high - low) + low)
            reserved_raw = int((p - (3 - resolution) + 100) / 200 * (high - low) + low)
            self.assertGreater(abs(naive_raw - raw) * resolution, 3)
            self.assertLessEqual(abs(reserved_raw - raw) * resolution, 3)


if __name__ == "__main__": unittest.main()
