"""02 — camera measurements update the gyro-propagated estimate.

Sources:
tracking-test-bench @ 0c176f1f:
  tracking/guidance-core/src/fgs_angle_boundary.rs: test
    nonidentity_pixel_and_registration_maps_remain_two_distinct_stages supplies
    (103,198)-(100,200) px -> (4,-17) microradians -> (34,2) microradians;
    CentroidSolution,
    FgsAngleBoundary::tracked / tracked_observation, covariance transformation.
  tracking/guidance-core/src/guidance_message.rs: GuidanceMessage,
    GuidanceObservation, ExposureWindow (midpoint, duration_us).
  tracking/guidance-core/src/gnc_loop.rs: observation conversion and GncTickReport.
  tracking/gnc/gnc-los/src/estimator.rs: delayed centroid attachment and replay.
  docs/plans/gnc-estimator-port.md: GNC comparison/fusion-bench evidence.
  docs/plans/los-estimator-guidance-server-plan.md: fusion-bench acceptance cases.
  docs/plans/camera-frame-timing.md: exposure-time placement, not arrival time.
  docs/reference/gyro-camera-agreement.md: bench-specific optical calibration.
aperture1-fsw @ bded84c:
  docs/plans/payload-runner.md: ROI centroid alone is not absolute attitude;
    qualified/fused boresight publication needs additional inputs.

Architecture: aperture1-fsw @ 8d2c22758ff9220e466f88cd78539813a3166846,
  docs/plans/figures/fsw-architecture.svg (process ownership and links).
"""
from story import FlowScene


class FgsFusion(FlowScene):
    def construct(self):
        self.opening("02", "Camera + gyro fusion")
        self.explain("camera_a", "CentroidSolution", ["pixel: (103, 198)", "reference: (100, 200)", "offset: (3, −2) pixels"])
        self.transfer("camera_guide", "(3, −2) px")
        self.explain("stabilization", "Camera calibration", ["(3, −2) pixels", "→ (4, −17) µrad", "GuidanceMessage.alpha"])
        self.explain("stabilization", "Boresight registration", ["(4, −17) µrad", "→ (34, 2) µrad", "angle + covariance"], morph_line=(1, 1))
        self.transfer("gyro", "gyro delta + time tag")
        self.explain("stabilization", "Exposure-aligned update", ["attach at exposure midpoint", "correct history", "replay to the current tick"])
        self.transfer("gyro_fsm", "gyro / FSM samples")
        self.explain("astrometric", "Fused attitude", ["stellar measurement", "+ gyro propagation", "+ FSM pointing correction"])
        self.finish()
