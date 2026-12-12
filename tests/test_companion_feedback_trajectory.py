"""Feedback-paced coordinated body trajectories; no model, camera or serial I/O."""
import json
import math
import unittest

from so101_human_follow.companion import CompanionMotion
from so101_human_follow.motion_feedback import BodyMotionMonitor


YAW, SHOULDER, ELBOW = "shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos"
PITCH, ROLL, GRIPPER = "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"
BODY = (SHOULDER, ELBOW)
RATIO = 1.05 / 1.02


class FeedbackTrajectoryTest(unittest.TestCase):
    def setUp(self):
        self.origin = {YAW: -25., SHOULDER: -30., ELBOW: 4.,
                       PITCH: -98., ROLL: 20., GRIPPER: 25.}
        self.limits = {joint: (-100., 100.) for joint in self.origin}
        self.limits[GRIPPER] = (0., 100.)

    def motion(self, **changes):
        return CompanionMotion(self.origin, self.limits, face_only=True, gaze_axes=(YAW,),
                               expressive=True, continuous_expression=True,
                               hand_interaction=True, **changes)

    def step(self, motion, measured, **changes):
        options = dict(face_target=(.5, .5), measured_positions=measured,
                       max_command_lead=1., gaze_delta=(0., 0.))
        options.update(changes)
        return motion.step(.05, **options)

    def check_limits(self, motion, targets, measured, previous, amplitude=1.):
        for joint in BODY:
            self.assertLessEqual(abs(targets[joint] - measured[joint]), 3.000000001)
            self.assertLessEqual(abs(targets[joint] - previous[joint]), 3. * .05 * amplitude + 1e-9)
            self.assertTrue(motion._bounds[joint][0] <= targets[joint] <= motion._bounds[joint][1])
        nominal = (motion.trajectory_feedback.get("nominal_targets", targets)
                   if motion.feedback_tracking_compensation else targets)
        self.assertAlmostEqual(1.05 * (nominal[SHOULDER] - self.origin[SHOULDER])
                               + 1.02 * (nominal[ELBOW] - self.origin[ELBOW]), 0., places=8)
        self.assertLessEqual(abs(1.05 * (targets[SHOULDER] - self.origin[SHOULDER])
                                 + 1.02 * (targets[ELBOW] - self.origin[ELBOW])), 6.)

    def test_quantized_loaded_pair_reverses_for_multiple_real_cycles_with_write_ack(self):
        motion = self.motion(require_expression_write_ack=True)
        measured, previous = dict(self.origin), dict(self.origin)
        physical = dict(self.origin)
        quantum = {SHOULDER: 200. / 2398., ELBOW: 200. / 2217.}
        pending = []
        samples, signed_steps = [], {joint: [] for joint in BODY}
        for tick in range(2200):
            targets = self.step(motion, measured)
            self.check_limits(motion, targets, measured, previous)
            self.assertTrue(motion.trajectory_feedback["write_pending"])
            # A dispatched SDK command alone must not manufacture encoder proof.
            motion.acknowledge_expression_write(accepted=True, sent_targets=targets)
            pending.append({joint: targets[joint] for joint in BODY})
            if len(pending) > 3:
                command = pending.pop(0)
                for joint in BODY:
                    error = command[joint] - physical[joint]
                    advance = math.copysign(min(max(0., abs(error) - 1.08), .08), error)
                    physical[joint] += advance
                    before = measured[joint]
                    measured[joint] = self.origin[joint] + round(
                        (physical[joint] - self.origin[joint]) / quantum[joint]) * quantum[joint]
                    signed_steps[joint].append(measured[joint] - before)
            samples.append(measured[SHOULDER])
            previous = targets
        self.assertGreaterEqual(motion.trajectory_feedback["cycle"], 5)
        for joint in BODY:
            self.assertTrue(any(delta > .05 for delta in signed_steps[joint]))
            self.assertTrue(any(delta < -.05 for delta in signed_steps[joint]))
        self.assertGreater(max(samples) - min(samples), 5.)
        self.assertEqual(motion._origin, {joint: self.origin[joint] for joint in motion.active_joints})

    def test_sub_encoder_steps_accumulate_until_real_breakaway_instead_of_freezing(self):
        motion = self.motion()
        measured, previous = dict(self.origin), dict(self.origin)
        first_phase = None
        moved = False
        for tick in range(220):
            targets = self.step(motion, measured, max_step=.01)
            self.check_limits(motion, targets, measured, previous)
            if first_phase is None:
                first_phase = motion._expression_phase
            for joint in BODY:
                error = targets[joint] - measured[joint]
                if abs(error) >= .085:
                    measured[joint] += math.copysign(.085, error)
                    moved = True
            previous = targets
        self.assertTrue(moved)
        self.assertGreater(motion._expression_phase, first_phase + .1)
        self.assertGreater(measured[SHOULDER] - self.origin[SHOULDER], .5)

    def test_frozen_pair_freezes_virtual_phase_at_fixed_lead_without_cycles(self):
        motion = self.motion()
        previous = dict(self.origin)
        for _ in range(800):
            targets = self.step(motion, self.origin)
            self.check_limits(motion, targets, self.origin, previous)
            previous = targets
        phase, stroke = motion._expression_phase, motion._continuous_stroke
        self.assertEqual(motion.trajectory_feedback["waiting_reason"], "lead_limit")
        for _ in range(400):
            self.step(motion, self.origin)
        self.assertEqual(motion._expression_phase, phase)
        self.assertEqual(motion._continuous_stroke, stroke)
        self.assertEqual(motion.trajectory_feedback["cycle"], 0)

    def test_small_frozen_stroke_cannot_pass_an_endpoint_using_time_or_small_error(self):
        motion = self.motion()
        motion.set_behavior("listen")
        for _ in range(1200):
            self.step(motion, self.origin)
        self.assertEqual(motion.trajectory_feedback["cycle"], 0)
        self.assertEqual(motion.trajectory_feedback["waiting_reason"], "endpoint_feedback")
        phase = motion._expression_phase
        for _ in range(200):
            self.step(motion, self.origin)
        self.assertEqual(motion._expression_phase, phase)
        self.assertTrue(all(abs(value) < 1e-9 for value in
                            motion.trajectory_feedback["measured_progress"].values()))

    def test_one_frozen_partner_cannot_be_masked_by_the_moving_axis(self):
        motion, measured = self.motion(), dict(self.origin)
        for _ in range(1600):
            targets = self.step(motion, measured)
            measured[SHOULDER] = targets[SHOULDER]
        self.assertEqual(motion.trajectory_feedback["cycle"], 0)
        self.assertIn(motion.trajectory_feedback["waiting_reason"], ("lead_limit", "endpoint_feedback"))

    def test_loaded_static_error_does_not_falsely_acknowledge_an_unmoved_reverse_leg(self):
        motion, measured = self.motion(), dict(self.origin)
        for _ in range(1800):
            targets = self.step(motion, measured, amplitude=.6)
            for joint in BODY:
                error = targets[joint] - measured[joint]
                if abs(error) > 2.05:
                    measured[joint] += math.copysign(min(abs(error) - 2.05, .08), error)
        # A four-unit path cannot reverse a symmetric >2.05 deadband. Keep the
        # conservative lead and report that fact instead of declaring success.
        self.assertEqual(motion.trajectory_feedback["cycle"], 0)
        self.assertEqual(motion.trajectory_feedback["waiting_reason"], "endpoint_feedback")
        self.assertEqual(motion._trajectory["segment"], 1)
        self.assertLessEqual(abs(targets[SHOULDER] - measured[SHOULDER]), 3.)

    def test_body_write_rejection_rolls_back_only_body_not_healthy_yaw_and_hand(self):
        motion, measured = self.motion(require_expression_write_ack=True), dict(self.origin)
        original_phase = motion._expression_phase
        targets = self.step(motion, measured, gaze_delta=(.2, 0.), hand_open=1.)
        self.assertEqual(motion._expression_phase, original_phase)
        yaw, gripper = motion._last_positions[YAW], motion._last_positions[GRIPPER]
        motion.acknowledge_expression_write(accepted=False)
        self.assertEqual(motion._expression_phase, original_phase)
        self.assertEqual({joint: motion._last_positions[joint] for joint in BODY},
                         {joint: self.origin[joint] for joint in BODY})
        self.assertEqual(motion._last_positions[YAW], yaw)
        self.assertEqual(motion._last_positions[GRIPPER], gripper)
        self.assertGreater(yaw, self.origin[YAW])
        self.assertGreater(gripper, self.origin[GRIPPER])
        self.assertEqual(motion.trajectory_feedback["waiting_reason"], "write_rejected")
        # Explicit clearing at the start of another engine poll is a safe no-op.
        motion.acknowledge_expression_write(accepted=False)
        new = self.step(motion, measured)
        self.assertEqual(motion._expression_phase, original_phase)
        motion.acknowledge_expression_write(accepted=True, sent_targets=new)
        self.assertGreater(motion._expression_phase, original_phase)

    def test_missing_or_clamped_body_write_does_not_commit_candidate_phase(self):
        for kind in ("missing", "clamped", "not_dispatched"):
            with self.subTest(kind=kind):
                motion, measured = self.motion(require_expression_write_ack=True), dict(self.origin)
                targets = self.step(motion, measured)
                phase = motion._expression_phase
                if kind == "missing":
                    del targets[ELBOW]
                elif kind == "clamped":
                    targets[ELBOW] += .01
                if kind != "not_dispatched":
                    motion.acknowledge_expression_write(accepted=True, sent_targets=targets)
                else:
                    self.step(motion, measured)
                self.assertEqual(motion._expression_phase, phase)

    def test_sdk_acceptance_without_motion_cannot_acknowledge_a_small_endpoint(self):
        motion = self.motion(require_expression_write_ack=True)
        motion.set_behavior("listen")
        for _ in range(1000):
            targets = self.step(motion, self.origin)
            motion.acknowledge_expression_write(accepted=True, sent_targets=targets)
        self.assertEqual(motion.trajectory_feedback["cycle"], 0)
        self.assertEqual(motion.trajectory_feedback["waiting_reason"], "endpoint_feedback")

    def test_pause_and_resume_reconnect_from_measurement_without_widening_origin(self):
        motion, measured = self.motion(), dict(self.origin)
        for _ in range(70):
            measured.update(self.step(motion, measured))
        origin, bounds = dict(motion._origin), dict(motion._bounds)
        phase = motion._expression_phase
        for _ in range(20):
            targets = self.step(motion, measured, expression_active=False)
            self.assertEqual(motion._expression_phase, phase)
            self.assertEqual({joint: targets[joint] for joint in BODY},
                             {joint: measured[joint] for joint in BODY})
        measured[SHOULDER] += .3
        measured[ELBOW] -= .2
        motion.resume_from(measured)
        targets = self.step(motion, measured)
        for joint in BODY:
            self.assertLessEqual(abs(targets[joint] - measured[joint]), .150000001)
        self.assertEqual(motion._origin, origin)
        self.assertEqual(motion._bounds, bounds)

    def test_feedback_is_detached_serializable_and_pending_metadata_is_truthful(self):
        motion = self.motion(require_expression_write_ack=True)
        targets = self.step(motion, self.origin)
        feedback = motion.trajectory_feedback
        json.dumps(feedback, allow_nan=False)
        self.assertTrue(feedback["write_pending"])
        self.assertEqual(feedback["phase"], 0.)
        self.assertGreater(feedback["candidate_phase"], 0.)
        feedback["paced_targets"][SHOULDER] = 999.
        self.assertNotEqual(motion.trajectory_feedback["paced_targets"][SHOULDER], 999.)
        motion.acknowledge_expression_write(accepted=True, sent_targets=targets)
        self.assertFalse(motion.trajectory_feedback["write_pending"])
        self.assertTrue(motion.trajectory_feedback["write_accepted"])
        self.assertGreater(motion.trajectory_feedback["phase"], 0.)

    def test_ack_option_and_ack_argument_are_strict_booleans(self):
        with self.assertRaises(ValueError):
            self.motion(require_expression_write_ack=1)
        with self.assertRaises(ValueError):
            self.motion().acknowledge_expression_write(accepted=1)

    def test_zero_amplitude_or_output_limit_never_consumes_empty_cycles(self):
        for changes in (dict(amplitude=0.), dict(max_step=0.)):
            with self.subTest(changes=changes):
                motion = self.motion()
                for _ in range(500):
                    targets = self.step(motion, self.origin, **changes)
                    self.assertEqual({joint: targets[joint] for joint in BODY},
                                     {joint: self.origin[joint] for joint in BODY})
                self.assertEqual(motion._expression_phase, 0.)
                self.assertEqual(motion.trajectory_feedback["cycle"], 0)
                self.assertEqual(motion.trajectory_feedback["waiting_reason"], "output_limit")

    def test_feedback_reports_guard_hold_instead_of_advancing(self):
        motion = self.motion()
        measured = dict(self.origin)
        measured[SHOULDER] += 13.
        targets = self.step(motion, measured)
        self.assertEqual(targets[SHOULDER], measured[SHOULDER])
        self.assertEqual(motion._expression_phase, 0.)
        self.assertEqual(motion.trajectory_feedback["waiting_reason"], "body_pose_outside_envelope")

    def test_compensation_completes_measured_slow_cycles_with_205_static_error_and_quantization(self):
        motion = self.motion(require_expression_write_ack=True, feedback_tracking_compensation=True)
        measured, physical, previous = dict(self.origin), dict(self.origin), dict(self.origin)
        quantum = {SHOULDER: 200. / 2398., ELBOW: 200. / 2217.}
        monitor, sent, nominal = BodyMotionMonitor(), {}, {}
        positions, biases, deltas = [], [], {joint: [] for joint in BODY}
        effective_lead = 3. - 200. / 2217.
        for tick in range(2200):
            status = monitor.update(tick * .05, measured, sent, nominal_targets=nominal or None)
            self.assertNotEqual(status["state"], "stalled", (tick, status, motion.trajectory_feedback))
            targets = self.step(motion, measured, amplitude=.6, expression_command_lead=effective_lead)
            self.check_limits(motion, targets, measured, previous, amplitude=.6)
            for joint in BODY:
                self.assertLessEqual(abs(targets[joint] - measured[joint]), effective_lead + 1e-9)
            motion.acknowledge_expression_write(accepted=True, sent_targets=targets)
            for joint in BODY:
                error = targets[joint] - physical[joint]
                physical[joint] += math.copysign(min(max(0., abs(error) - 2.05), .08), error)
                before = measured[joint]
                measured[joint] = self.origin[joint] + round(
                    (physical[joint] - self.origin[joint]) / quantum[joint]) * quantum[joint]
                deltas[joint].append(measured[joint] - before)
            previous = targets
            sent = {joint: targets[joint] for joint in BODY}
            feedback = motion.trajectory_feedback
            nominal = feedback["nominal_targets"] if feedback["waiting_reason"] == "endpoint_feedback" else None
            positions.append(measured[SHOULDER] - self.origin[SHOULDER])
            biases.append(motion.trajectory_feedback["tracking_compensation"]["bias"][SHOULDER])
        self.assertGreaterEqual(motion.trajectory_feedback["cycle"], 3, motion.trajectory_feedback)
        self.assertGreater(max(positions), 3.4)
        self.assertTrue(any(bias > .8 for bias in biases))
        self.assertTrue(any(bias < -.8 for bias in biases))
        for values in deltas.values():
            self.assertTrue(any(delta > .05 for delta in values))
            self.assertTrue(any(delta < -.05 for delta in values))
        self.assertLessEqual(max(map(abs, biases)), 2.5)

    def test_compensation_cannot_learn_or_ramp_bias_from_never_moving_encoders(self):
        motion = self.motion(require_expression_write_ack=True, feedback_tracking_compensation=True)
        for _ in range(900):
            targets = self.step(motion, self.origin, amplitude=.6)
            motion.acknowledge_expression_write(accepted=True, sent_targets=targets)
            tracking = motion.trajectory_feedback["tracking_compensation"]
            self.assertFalse(tracking["response_verified"])
            self.assertEqual(tracking["bias"], dict.fromkeys(BODY, 0.))
            self.assertEqual(tracking["proven_residual_cap"], dict.fromkeys(BODY, 0.))
        self.assertEqual(motion.trajectory_feedback["cycle"], 0)

    def test_one_responding_axis_cannot_authorize_coordinated_load_compensation(self):
        for responding in BODY:
            with self.subTest(responding=responding):
                motion = self.motion(require_expression_write_ack=True, feedback_tracking_compensation=True)
                measured = dict(self.origin)
                for _ in range(350):
                    targets = self.step(motion, measured, amplitude=.6)
                    motion.acknowledge_expression_write(accepted=True, sent_targets=targets)
                    tracking = motion.trajectory_feedback["tracking_compensation"]
                    self.assertFalse(tracking["response_verified"])
                    self.assertEqual(tracking["proven_residual_cap"], dict.fromkeys(BODY, 0.))
                    self.assertEqual(tracking["bias"], dict.fromkeys(BODY, 0.))
                    error = targets[responding] - measured[responding]
                    measured[responding] += math.copysign(min(max(0., abs(error) - 2.05), .08), error)
                self.assertTrue(motion._tracking_compensation["response"][responding]["seen"])
                self.assertEqual(motion.trajectory_feedback["cycle"], 0)

    def test_compensation_pause_clears_load_proof_and_rejected_write_does_not_integrate(self):
        motion = self.motion(require_expression_write_ack=True, feedback_tracking_compensation=True)
        measured = dict(self.origin)
        for _ in range(200):
            targets = self.step(motion, measured, amplitude=.6)
            motion.acknowledge_expression_write(accepted=True, sent_targets=targets)
            for joint in BODY:
                error = targets[joint] - measured[joint]
                measured[joint] += math.copysign(min(max(0., abs(error) - 2.05), .08), error)
        self.assertTrue(motion._tracking_compensation["verified"])
        self.assertGreater(motion._tracking_compensation["bias"][SHOULDER], .1)
        before = json.loads(json.dumps(motion._tracking_compensation))
        self.step(motion, measured, amplitude=.6)
        self.assertEqual(motion._tracking_compensation, before)
        motion.acknowledge_expression_write(accepted=False)
        self.assertEqual(motion._tracking_compensation, before)
        self.step(motion, measured, expression_active=False)
        self.assertEqual(motion._tracking_compensation["bias"], dict.fromkeys(BODY, 0.))
        self.assertFalse(motion._tracking_compensation["verified"])
        self.assertEqual(motion._tracking_compensation["learned_cap"], dict.fromkeys(BODY, 0.))

    def test_pose_resume_drops_previous_bias_and_requires_fresh_encoder_response(self):
        motion = self.motion(require_expression_write_ack=True, feedback_tracking_compensation=True)
        measured = dict(self.origin)
        for _ in range(200):
            targets = self.step(motion, measured, amplitude=.6)
            motion.acknowledge_expression_write(accepted=True, sent_targets=targets)
            for joint in BODY:
                error = targets[joint] - measured[joint]
                measured[joint] += math.copysign(min(max(0., abs(error) - 2.05), .08), error)
        self.assertGreater(abs(motion._tracking_compensation["bias"][SHOULDER]), .1)
        original_bounds = dict(motion._bounds)
        measured[SHOULDER] += .4
        measured[ELBOW] -= .4 * RATIO
        motion.resume_from(measured)
        for _ in range(100):
            targets = self.step(motion, measured, amplitude=.6)
            motion.acknowledge_expression_write(accepted=True, sent_targets=targets)
            tracking = motion.trajectory_feedback["tracking_compensation"]
            self.assertFalse(tracking["response_verified"])
            self.assertEqual(tracking["bias"], dict.fromkeys(BODY, 0.))
            self.assertEqual(tracking["proven_residual_cap"], dict.fromkeys(BODY, 0.))
        self.assertEqual(motion._bounds, original_bounds)

    def test_learned_bias_cannot_keep_growing_after_real_response_stops(self):
        motion = self.motion(feedback_tracking_compensation=True)
        measured = dict(self.origin)
        for _ in range(130):
            targets = self.step(motion, measured, amplitude=.6)
            for joint in BODY:
                error = targets[joint] - measured[joint]
                measured[joint] += math.copysign(min(max(0., abs(error) - 2.05), .08), error)
        self.assertTrue(motion._tracking_compensation["verified"])
        self.assertGreater(motion._tracking_compensation["bias"][SHOULDER], .1)
        for _ in range(12):
            self.step(motion, measured, amplitude=.6)
        bias = {joint: abs(value) for joint, value in motion._tracking_compensation["bias"].items()}
        cap = dict(motion._tracking_compensation["learned_cap"])
        for _ in range(500):
            targets = self.step(motion, measured, amplitude=.6)
            for joint in BODY:
                self.assertLessEqual(abs(motion._tracking_compensation["bias"][joint]), bias[joint] + 1e-12)
            self.assertEqual(motion._tracking_compensation["learned_cap"], cap)
            bias = {joint: abs(value) for joint, value in motion._tracking_compensation["bias"].items()}
            for joint in BODY:
                self.assertLessEqual(abs(targets[joint] - measured[joint]), 3.000000001)
        self.assertEqual(motion.trajectory_feedback["cycle"], 0)

    def test_partner_response_cannot_increase_frozen_axis_bias_or_residual_cap(self):
        for frozen in BODY:
            with self.subTest(frozen=frozen):
                motion = self.motion(feedback_tracking_compensation=True)
                measured = dict(self.origin)
                for tick in range(450):
                    targets = self.step(motion, measured, amplitude=.6)
                    for joint in BODY:
                        if tick < 130 or joint != frozen:
                            error = targets[joint] - measured[joint]
                            measured[joint] += math.copysign(min(max(0., abs(error) - 2.05), .08), error)
                    if tick == 142:
                        bias = abs(motion._tracking_compensation["bias"][frozen])
                        cap = motion._tracking_compensation["learned_cap"][frozen]
                    elif tick > 142:
                        self.assertLessEqual(abs(motion._tracking_compensation["bias"][frozen]), bias + 1e-12)
                        self.assertEqual(motion._tracking_compensation["learned_cap"][frozen], cap)
                        bias = abs(motion._tracking_compensation["bias"][frozen])
                self.assertEqual(motion.trajectory_feedback["cycle"], 0)

    def test_encoder_drift_opposite_accepted_goal_changes_cannot_authorize_bias(self):
        motion = self.motion(require_expression_write_ack=True, feedback_tracking_compensation=True)
        measured = dict(self.origin)
        for _ in range(80):
            targets = self.step(motion, measured, amplitude=.6)
            motion.acknowledge_expression_write(accepted=True, sent_targets=targets)
            tracking = motion.trajectory_feedback["tracking_compensation"]
            self.assertFalse(tracking["response_verified"])
            self.assertEqual(tracking["bias"], dict.fromkeys(BODY, 0.))
            self.assertEqual(tracking["proven_residual_cap"], dict.fromkeys(BODY, 0.))
            measured[SHOULDER] -= .02
            measured[ELBOW] += .02 * RATIO

    def test_compensation_with_actuation_delay_and_smaller_lead_still_reverses(self):
        motion = self.motion(require_expression_write_ack=True, feedback_tracking_compensation=True)
        measured, physical, previous = dict(self.origin), dict(self.origin), dict(self.origin)
        commands, signed = [], {joint: [] for joint in BODY}
        monitor, sent, nominal = BodyMotionMonitor(), {}, {}
        completed_seams = 0
        seam = (motion._trajectory["cycle"], motion._trajectory["segment"])
        original_bounds = dict(motion._bounds)
        effective_lead = 3. - 200. / 2217.
        for tick in range(2000):
            status = monitor.update(tick * .05, measured, sent, nominal_targets=nominal or None)
            self.assertNotEqual(status["state"], "stalled", (tick, status, motion.trajectory_feedback))
            targets = self.step(motion, measured, amplitude=.6, expression_command_lead=effective_lead)
            self.check_limits(motion, targets, measured, previous, amplitude=.6)
            for joint in BODY:
                self.assertLessEqual(abs(targets[joint] - measured[joint]), effective_lead + 1e-9)
            motion.acknowledge_expression_write(accepted=True, sent_targets=targets)
            current_seam = (motion._trajectory["cycle"], motion._trajectory["segment"])
            # Segment/cycle acceptance requires encoders at the uncorrected
            # nominal endpoint, never merely near a compensated hardware Goal.
            if seam[1] is not None and current_seam != seam:
                completed_seams += 1
                for joint in BODY:
                    self.assertLessEqual(abs(motion.trajectory_feedback["nominal_targets"][joint]
                                             - measured[joint]), .600000001)
            seam = current_seam
            commands.append({joint: targets[joint] for joint in BODY})
            if len(commands) > 3:
                delayed = commands.pop(0)
                for joint in BODY:
                    error = delayed[joint] - physical[joint]
                    physical[joint] += math.copysign(min(max(0., abs(error) - 2.05), .08), error)
                    old = measured[joint]
                    quantum = 200. / (2398. if joint == SHOULDER else 2217.)
                    measured[joint] = self.origin[joint] + round(
                        (physical[joint] - self.origin[joint]) / quantum) * quantum
                    signed[joint].append(measured[joint] - old)
            previous = targets
            sent = {joint: targets[joint] for joint in BODY}
            feedback = motion.trajectory_feedback
            nominal = feedback["nominal_targets"] if feedback["waiting_reason"] == "endpoint_feedback" else None
        self.assertGreaterEqual(motion.trajectory_feedback["cycle"], 3, motion.trajectory_feedback)
        self.assertGreaterEqual(completed_seams, 6)
        self.assertEqual(motion._bounds, original_bounds)
        for values in signed.values():
            self.assertTrue(any(delta > .05 for delta in values))
            self.assertTrue(any(delta < -.05 for delta in values))

    def test_independent_signed_loads_and_friction_survive_delayed_quantized_return_and_resume(self):
        cases = {
            "symmetric_friction": None,
            "coupled_gravity": {SHOULDER: 2.05, ELBOW: -2.05 * RATIO},
            "same_sign_gravity": {SHOULDER: 2.05, ELBOW: 2.05},
            "shoulder_gravity_only": {SHOULDER: 2.05, ELBOW: 0.},
        }
        for name, loads in cases.items():
            with self.subTest(load=name):
                motion = self.motion(require_expression_write_ack=True, feedback_tracking_compensation=True)
                measured, physical, previous = dict(self.origin), dict(self.origin), dict(self.origin)
                commands, signed = [], {joint: [] for joint in BODY}
                monitor, sent, nominal = BodyMotionMonitor(), {}, {}
                original_bounds = dict(motion._bounds)
                effective_lead = 3. - 200. / 2217.
                completed_seams, seam = 0, None
                for tick in range(2800):
                    paused = 170 <= tick < 175
                    old_bias = dict(motion._tracking_compensation["bias"])
                    if tick == 175:
                        motion.resume_from(measured)
                        previous = dict(measured)
                        nominal = {}
                    status = monitor.update(tick * .05, measured, sent, active=not paused,
                                            nominal_targets=nominal or None)
                    self.assertNotEqual(status["state"], "stalled", (tick, status, motion.trajectory_feedback))
                    targets = self.step(motion, measured, amplitude=.6, expression_active=not paused,
                                        expression_command_lead=effective_lead)
                    if not paused:
                        self.check_limits(motion, targets, measured, previous, amplitude=.6)
                        for joint in BODY:
                            self.assertLessEqual(abs(targets[joint] - measured[joint]), effective_lead + 1e-9)
                    motion.acknowledge_expression_write(accepted=True, sent_targets=targets)
                    current = (motion._trajectory["cycle"], motion._trajectory["segment"])
                    if not paused and tick != 175 and seam is not None and current != seam:
                        completed_seams += 1
                        for joint in BODY:
                            self.assertLessEqual(abs(motion.trajectory_feedback["nominal_targets"][joint]
                                                     - measured[joint]), .600000001)
                    seam = current
                    tracking = motion.trajectory_feedback["tracking_compensation"]
                    for joint in BODY:
                        self.assertLessEqual(abs(tracking["bias"][joint]), 2.5)
                        self.assertLessEqual(tracking["proven_residual_cap"][joint], 2.5)
                        if not paused and tick != 175:
                            self.assertLessEqual(abs(tracking["bias"][joint] - old_bias[joint]), .020000001)
                    commands.append({joint: targets[joint] for joint in BODY})
                    if len(commands) > 3:
                        delayed = commands.pop(0)
                        for joint in BODY:
                            error = delayed[joint] - physical[joint]
                            if loads is None:
                                delta = math.copysign(min(max(0., abs(error) - 2.05), .08), error)
                            else:
                                error -= loads[joint]
                                delta = math.copysign(min(abs(error), .08), error)
                            physical[joint] += delta
                            old = measured[joint]
                            quantum = 200. / (2398. if joint == SHOULDER else 2217.)
                            measured[joint] = self.origin[joint] + round(
                                (physical[joint] - self.origin[joint]) / quantum) * quantum
                            signed[joint].append(measured[joint] - old)
                    self.assertLessEqual(abs(1.05 * (measured[SHOULDER] - self.origin[SHOULDER])
                                             + 1.02 * (measured[ELBOW] - self.origin[ELBOW])), 6.)
                    previous, sent = targets, {joint: targets[joint] for joint in BODY}
                    feedback = motion.trajectory_feedback
                    nominal = (feedback["nominal_targets"] if not paused
                               and feedback["waiting_reason"] == "endpoint_feedback" else None)
                self.assertGreaterEqual(motion.trajectory_feedback["cycle"], 3, motion.trajectory_feedback)
                self.assertGreaterEqual(completed_seams, 6)
                self.assertEqual(motion._bounds, original_bounds)
                for values in signed.values():
                    self.assertTrue(any(delta > .05 for delta in values))
                    self.assertTrue(any(delta < -.05 for delta in values))

    def test_frozen_unfinished_nominal_endpoint_cannot_hide_inside_proven_hardware_static_error(self):
        motion = self.motion(require_expression_write_ack=True, feedback_tracking_compensation=True)
        measured, physical = dict(self.origin), dict(self.origin)
        monitor, sent, nominal, commands = BodyMotionMonitor(), {}, {}, []
        loads = {SHOULDER: 2.05, ELBOW: -2.05 * RATIO}
        frozen, fault = None, None
        for tick in range(700):
            paused = 170 <= tick < 175
            if tick == 175:
                motion.resume_from(measured)
                nominal = {}
            status = monitor.update(tick * .05, measured, sent, active=not paused,
                                    nominal_targets=nominal or None)
            if status["state"] == "stalled":
                fault = tick
                break
            targets = self.step(motion, measured, amplitude=.6, expression_active=not paused,
                                expression_command_lead=3. - 200. / 2217.)
            motion.acknowledge_expression_write(accepted=True, sent_targets=targets)
            feedback = motion.trajectory_feedback
            if (frozen is None and not paused and feedback["waiting_reason"] == "endpoint_feedback"
                    and max(abs(feedback["nominal_targets"][joint] - measured[joint]) for joint in BODY) > .6
                    and max(abs(targets[joint] - measured[joint]) for joint in BODY) <= 2.5):
                frozen = tick
            commands.append({joint: targets[joint] for joint in BODY})
            if len(commands) > 3:
                delayed = commands.pop(0)
                if frozen is None:
                    for joint in BODY:
                        error = delayed[joint] - loads[joint] - physical[joint]
                        physical[joint] += math.copysign(min(abs(error), .08), error)
                        quantum = 200. / (2398. if joint == SHOULDER else 2217.)
                        measured[joint] = self.origin[joint] + round(
                            (physical[joint] - self.origin[joint]) / quantum) * quantum
            sent = {joint: targets[joint] for joint in BODY}
            nominal = (feedback["nominal_targets"] if not paused
                       and feedback["waiting_reason"] == "endpoint_feedback" else None)
        self.assertIsNotNone(frozen, motion.trajectory_feedback)
        self.assertIsNotNone(fault, (status, motion.trajectory_feedback))
        self.assertLessEqual((fault - frozen) * .05, 3.6)
        self.assertEqual(motion.trajectory_feedback["cycle"], 0)


if __name__ == "__main__":
    unittest.main()
