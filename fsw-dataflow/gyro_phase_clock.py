"""05 — gyro phase samples steer the bench personality-module clock.

Sources:
tracking-test-bench @ 0c176f1f:
  hardware/src/exail/messages/mod.rs: BASE variants interpret TagAndBase.
  hardware/src/exail/phase_lock.rs: 32 MHz TIME_BASE clock, 31.25 ns/count,
    16000-count modulus; unwraps_forward_and_reverse_across_zero test supplies
    raw 15998,2 -> continuous 15998,16002. Their mean is derived here as 16000
    counts = 500 us; this is an unwrapped coordinate, not a wall-clock stamp.
    UnwrappedPhaseWindow, BoundedPiController, DivergenceGuard.
  test-bench/src/apps/guidance_server/phase_lock.rs: forward_samples.
  hardware/src/personality_module/sync_clock_client.rs: PhaseSamplePublisher.
  hardware/src/personality_module/sync_clock_wire.rs: PhaseSample, ClockStatus,
    PhaseLockStatus and the FSM 2 kHz / gyro 500 Hz shared-clock contract.
  sync-clock/src/engine.rs: observe, tick, fixed target branch, bounded PI,
    write_period calls set_period(PwmBlock::Pwm1, period), timeout/divergence.
  hardware/src/personality_module/gyro_divider.rs: PWM1 channel 2 -> TC0
    channel 1 divide by four -> TIOB1 gyro sync; 500 us nominal high time.
  docs/plans/gyro-time-base-phase-lock.md: phase unwrapping rationale.
  docs/reference/control-loop-timing.md: shared-divider erratum supersedes
    the independent PWM description; use current code for wiring.
aperture1-fsw @ bded84c:
  process/personality/src/main.rs: AdcSweep thermal-control entry point.

Architecture: aperture1-fsw @ 8d2c22758ff9220e466f88cd78539813a3166846,
  docs/plans/figures/fsw-architecture.svg (process ownership and links).
"""
from story import FlowScene


class GyroPhaseClock(FlowScene):
    def construct(self):
        self.opening("05", "Gyro → phase clock")
        self.explain("gyro", "TIME_BASE", ["15,998 → 2 counts", "32 MHz · 31.25 ns/count", "wrap at 16,000"])
        self.transfer("gyro", "TIME_BASE")
        self.explain("stabilization", "PUB gyro/FSM", ["latest gyro phase sample", "time_base: u16", "gyro / FSM publication"])
        self.transfer("phase", "PhaseSample")
        self.explain("personality", "SUB gyro · unwrap", ["15,998 → 2", "→ 15,998 → 16,002", "continuous phase counts"])
        self.explain("personality", "Window mean", ["(15,998 + 16,002) / 2", "16,000 counts", "× 31.25 ns = 500 µs"])
        self.explain("personality", "FSM / gyro phasing", ["phase error → bounded PI", "PWM1 period correction", "2 kHz ÷ 4 → 500 Hz sync"])
        self.finish()
