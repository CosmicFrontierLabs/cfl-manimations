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
"""
from story import FlowScene


class GyroToLos(FlowScene):
    def construct(self):
        self.opening("01", "Gyro → line of sight")
        self.explain("gyro", "GyroInput", ["Δangle: (0.6, −0.4, 0.2) µrad", "device_time_tag", "GyroReadout: x / y / z"])
        self.transfer("gyro", "Δangle + time tag")
        self.explain("stabilization", "Tick · 2 ms", ["(0.6, −0.4, 0.2) µrad", "÷ 2 ms", "(0.3, −0.2, 0.1) mrad/s"])
        self.explain("stabilization", "GncLosEstimator", ["gyro rate + FSM state", "state + covariance", "line_of_sight_mrad"])
        self.transfer("gyro_fsm", "gyro / FSM samples")
        self.explain("astrometric", "Propagate between images", ["PUB gyro/FSM → SUB gyro/FSM", "gyro propagation", "FSM pointing correction"])
        self.finish()
