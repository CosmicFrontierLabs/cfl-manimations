"""01 — gyro data to line-of-sight estimates.

Sources (repository-relative paths, immutable revisions):
tracking-test-bench @ 0c176f1f:
  tracking/guidance-core/src/proto_control.rs: GyroReadout, GyroInput, clock domains.
  tracking/guidance-core/src/input_assembler.rs: InputAssembler, TickData.
  tracking/guidance-core/src/gnc_loop.rs: GncLoop::push unit conversion, GncTickReport.
  tracking/gnc/gnc-los/src/estimator.rs: Tick, Snapshot, Estimate, 500 Hz model.
  docs/plans/gnc-estimator-port.md: 500 Hz design and 2 ms control ticks.
aperture1-fsw @ bded84c:
  shared/ipc/src/stabilization.rs: GuideLock and State are status contracts.
  docs/plans/fsw-architecture.md: planned stabilization ownership.

Numerical example: tracking/guidance-core/src/gnc_loop.rs,
a_tick_the_controller_refuses_changes_nothing test uses rates [0.3,-0.2,0.1] mrad/s.
At the documented 2 ms tick these are increments [0.6,-0.4,0.2] microradians.
Architecture routes: aperture1-fsw @ 8d2c22758ff9220e466f88cd78539813a3166846,
docs/plans/figures/fsw-architecture.svg.

Control structure: tracking-test-bench @ 4aa03b4980786ada899fd8281b44b3eb0683b1fe,
  test-bench/src/apps/guidance_server/guidance_loop/control.rs:
    LoopController::camera_gyro, enabled/engaged gate, optional camera update.
  test-bench/src/apps/guidance_server/guidance_loop/runtime.rs:
    actuate_tick delivers the computed FsmCommand to the actuator sink.
The worked XY correction uses unit gain and opposite sign: rates (0.3,-0.2)
mrad/s times 0.002 s predict (0.6,-0.4) microradians; the FSM correction is
(-0.6,+0.4) microradians. Roll is not an FSM axis. The figure's PUB gyro/FSM
links carry identical copies to astrometric and personality.
"""
from story import FlowScene


class GyroToLos(FlowScene):
    def construct(self):
        self.opening("01", "Gyro → line of sight")
        self.explain("gyro", "GyroInput", ["Δangle: (0.6, −0.4, 0.2) µrad", "device_time_tag", "GyroReadout: x / y / z"])
        self.transfer("gyro", "Δangle + time tag")
        self.explain("stabilization", "Tick · 2 ms", ["(0.6, −0.4, 0.2) µrad", "÷ 2 ms", "(0.3, −0.2, 0.1) mrad/s"])
        self.explain("stabilization", "GncLosEstimator", ["gyro rate + FSM state", "state + covariance", "line_of_sight_mrad"])
        self.explain("stabilization", "Gyro-driven control", ["guide role held", "XY: (0.3, −0.2) mrad/s × 2 ms", "predicted motion: (0.6, −0.4) µrad"])
        self.explain("stabilization", "FSM command · unit gain", ["predicted XY: (0.6, −0.4) µrad", "correction: (−0.6, +0.4) µrad", "before the next camera frame"])
        self.transfer("fsm", "(−0.6, +0.4) µrad", reverse=True)
        self.explain("fsm", "Mirror cancels the motion", ["gyro motion: (+0.6, −0.4) µrad", "mirror: (−0.6, +0.4) µrad", "net XY: (0, 0) µrad"])
        self.explain("gyro_pub", "One PUB → two SUB", ["gyro sample + FSM command", "astrometric: propagate attitude", "personality: phase clock"])
        self.publish_gyro_fsm()
        self.finish()
