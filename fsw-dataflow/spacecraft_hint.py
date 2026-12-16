"""04 — spacecraft state, wire decoding, and planned hint ownership.

Sources:
cfl-ad-interface @ 08aa043:
  protocol/src/lib.rs: S2PId::SpacecraftState = 0, SpacecraftState, TimeStamp,
    EciQuaternion; network-byte-order decoding.
  protocol/src/tests.rs: spacecraft_state_vector, TIME and ATTITUDE fixtures.
  protocol/test-vectors/spacecraft_state.hex: committed byte vector. Timestamp
    0x12345678 seconds = 305419896; 0x000abcde micros = 703710. Attitude is
    [0.5,-0.5,0.5,0.5]. The scene decodes these values, not measured telemetry.
  protocol/src/icd.rs: SPACECRAFT_STATE at 10 Hz, unavailable fields are NaN.
aperture1-fsw @ bded84c:
  shared/ipc/src/astrometric.rs: camera-addressed Hint, validity checks,
    UpdatePointingHint, FrameResult.hint_sequence; this revision is explicit.
  process/astrometric/src/service.rs: active-binding command validation.
  docs/plans/fsw-astrometric.md: conductor sends/persists hint sequences.
  docs/plans/payload-runner.md: planned spacecraft-state consumption; quaternion
    differences for a residual-rate estimate, 0.1 deg/s starts solving only.
tracking-test-bench @ 0c176f1f:
  docs/reference/ad-bus-interface.md: canonical protocol repository pointer.

Architecture: aperture1-fsw @ 8d2c22758ff9220e466f88cd78539813a3166846,
  docs/plans/figures/fsw-architecture.svg (process ownership and links).
"""
from story import FlowScene


class SpacecraftToHint(FlowScene):
    def construct(self):
        self.opening("04", "Spacecraft → pointing hint")
        self.explain("spacecraft", "SPACECRAFT_STATE · 10 Hz", ["12 34 56 78 · 00 0a bc de", "timestamp bytes", "attitude + ephemeris"])
        self.transfer("spacecraft", "SpacecraftState", reverse=True)
        self.explain("comms", "Decode TimeStamp", ["0x12345678 → 305419896 s", "0x000abcde → 703710 µs", "305419896.703710 s"])
        self.transfer("state", "state + timestamp")
        self.explain("conductor", "REP SC → pointing hint", ["attitude: [0.5,−0.5,0.5,0.5]", "align boresight → RA / Dec", "sequence + validity interval"])
        self.transfer("hint", "UpdatePointingHint")
        self.explain("astrometric", "REP cmd · Hint", ["ra_rad · dec_rad", "valid_from ≤ captured", "captured < valid_until"])
        self.explain("astrometric", "FrameResult", ["solve around the hint", "hint_sequence", "captured · SolveStatus"])
        self.finish()
