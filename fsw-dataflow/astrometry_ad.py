"""03 — raw astrometry, exposure timing, and the AD publication boundary.

Sources:
aperture1-fsw @ bded84c:
  shared/ipc/src/astrometric.rs: Request, Reply, FrameResult, Plate, Stamp.
  shared/camera-interface/src/lib.rs: SensorReadout::exposure_centre and test
    a_row_centre_is_the_midpoint_of_its_rolling_shutter_window: row 64,
    line time 39,027 ns, pipeline delay 30 us, exposure 25 ms. Displayed offsets
    are derived: -30 + 64*39.027 = 2467.728 us; minus 12500 = -10032.272 us.
  process/astrometric/src/lib.rs: frame_exposure_centre and UTC conversion.
  process/astrometric/src/service.rs: command REP and raw frame-result PUB.
  docs/plans/fsw-astrometric.md: raw plates are not qualified P2S attitudes.
  docs/plans/payload-runner.md: task-window gate, qualification, no stale replay.
cfl-ad-interface @ 08aa043:
  protocol/src/lib.rs: FgsAttitudeEstimate, TimeStamp, EciQuaternion, P2SId.
  protocol/src/icd.rs: FGS_ATTITUDE_ESTIMATE approximately 10 Hz after
    START_TASK_WINDOW as guidance becomes available, stops on STOP_TASK_WINDOW.
tracking-test-bench @ 0c176f1f:
  docs/reference/ad-bus-interface.md: canonical ICD/code repository pointer.
  docs/reference/tracking-test-bench-layout.md: NSV455 full-frame readout
    measured at 3.97 Hz, reciprocal approximately 252 ms per frame.
  payload-sim/config/sim_configuration.rs: ASTROMETRIC_CAMERA full frames at
    4 Hz (0.25 s exposure), a simulator setting, not a flight solve timer.

Architecture: aperture1-fsw @ 8d2c22758ff9220e466f88cd78539813a3166846,
  docs/plans/figures/fsw-architecture.svg (process ownership and links).
"""
from story import FlowScene


class AstrometryToAd(FlowScene):
    def construct(self):
        self.opening("03", "Astrometry → spacecraft")
        self.explain("camera_b", "Full-frame readout", ["3.97 Hz · ≈252 ms", "SensorReadout", "row 64 · exposure 25 ms"])
        self.transfer("camera_plate", "frame + readout time")
        self.explain("astrometric", "Exposure centre", ["−30 + 64 × 39.027 µs", "= +2,467.728 µs", "−12,500 = −10,032.272 µs"])
        self.explain("astrometric", "FrameResult → Plate", ["captured · hint_sequence", "eci_to_camera: [x,y,z,w]", "boresight_rad"])
        self.explain("astrometric", "FgsAttitudeEstimate", ["time · attitude", "xyz_cov · fsm_saturation", "fusion + aberration correction"])
        self.transfer("attitude", "FgsAttitudeEstimate")
        self.explain("comms", "SUB P2S → SC TCP", ["time: seconds + micros", "attitude + covariance", "≈10 Hz output stream"])
        self.transfer("spacecraft", "P2S attitude")
        self.explain("spacecraft", "Astro Digital", ["FGS_ATTITUDE_ESTIMATE", "START_TASK_WINDOW → stream", "STOP_TASK_WINDOW → stop"])
        self.finish()
