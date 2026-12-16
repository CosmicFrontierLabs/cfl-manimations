"""05 — gyro phase samples steer the personality module's shared sync clock.

Sources:
tracking-test-bench @ 40d372e5b2a12d381283b4d7b838925ca673b603:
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
  docs/reference/timing/fig_phaselock.py: debugfs -> USB bridge -> SAM-E70,
    readback, 16-count step limit, 495-505 Hz envelope and adjacent-value dither.
  configs/bench/orin-005.json: target 6528, kp=-0.0024, ki=-0.001728,
    integral_limit=1000000, max_step=16.
  hardware-tools/src/bin/exail/gyro_tool/phase_lock.rs: forwards samples to
    sync-clock; the service owns the gains and update interval.
  sync-clock/src/engine.rs: 50 ms default interval, target branch lifted once,
    37129..37878 CPRD bounds, empty windows hold the divisor and integral.
  hardware/src/personality_module/pwm.rs and sync_clocks.rs: 75 MHz PWM1
    clock, live CPRDUPD2 write and CPRD2 readback.

Worked first update: mean 16000, lifted target 6528+16000=22528, error -6528
counts (-204 us). From zero integral over 0.05 s: integral=-326.4 count*s,
P=15.6672 and I=0.5640192 divisor ticks. Request 37516.2312192 is step-clamped
to 37516. The 16/75 MHz period increase is 0.213333 us per FSM cycle and
0.853333 us per four-cycle gyro period. The next-window arithmetic uses the
committed measured_plant_tuning_settles_worst_case_capture_within_5_seconds
test in exail/phase_lock.rs: 852*(37516-37498.86)*0.05=730.164 phase counts;
Rounding to a wire count gives 730, unwrapped 16730, error -5798 counts
(-181.1875 us). The same test supplies
the zero-drift divisor 37498.86 and its 37498/37499 dither. The hardware inset
expands the figure's personality-owned PM interface rather than another process.
aperture1-fsw @ bded84c:
  process/personality/src/main.rs: AdcSweep thermal-control entry point.

Architecture: aperture1-fsw @ 8d2c22758ff9220e466f88cd78539813a3166846,
  docs/plans/figures/fsw-architecture.svg (process ownership and links).
"""
from manim import Create, FadeIn, FadeOut, Line, MoveAlongPath, Rectangle, VGroup, VMobject

from story import BG, BLUE, GREEN, INK, TEAL, FlowScene, label


class GyroPhaseClock(FlowScene):
    def construct(self):
        self.opening("05", "Gyro → phase clock")
        self.explain("gyro", "TIME_BASE", ["Data Fixed → received sync", "15,998 → 2 counts", "32 MHz · 31.25 ns/count", "wrap at 16,000"])
        self.transfer("gyro", "TIME_BASE")
        self.explain("stabilization", "PUB gyro/FSM", ["latest gyro phase sample", "time_base: u16", "gyro / FSM publication"])
        self.transfer("phase", "PhaseSample")
        self.explain("personality", "SUB gyro · unwrap", ["15,998 → 2", "→ 15,998 → 16,002", "continuous phase counts"])
        self.explain("personality", "50 ms window mean", ["(15,998 + 16,002) / 2", "16,000 counts", "× 31.25 ns = 500 µs"])
        self.explain("personality", "Co-phase the sensors", ["FSM sensing-window centre", "204 µs × 32 = 6,528 counts", "lift target: 6,528 + 16,000", "= 22,528 on this branch"])
        self.explain("personality", "Phase error", ["16,000 − 22,528 = −6,528", "−6,528 × 31.25 ns", "= −204 µs"])
        self.explain("personality", "PI · 50 ms update", ["P: −0.0024 × −6,528", "= +15.6672 ticks", "∫error: 0 − 6,528 × 0.05", "= −326.4 count·s"])
        self.explain("personality", "Integral contribution", ["∫error clamp: ±1,000,000", "I: −0.001728 × −326.4", "= +0.5640192 ticks"])
        self.explain("personality", "Bound the period", ["37,500 + 15.6672 + 0.5640", "= 37,516.2312", "step clamp: +16 ticks", "CPRD: 37,500 → 37,516"])
        self.explain("personality", "Outer frequency bound", ["gyro: 495–505 Hz", "CPRD: 37,129–37,878", "37,516 stays inside"])
        self.explain("personality", "Write the shared clock", ["Orin debugfs → USB bridge", "SAM-E70 · PWM1 channel 2", "CPRDUPD2 ← 37,516", "CPRD2 readback = 37,516"])
        self.write_period()
        self.explain("personality", "2 kHz mirror sync", ["75 MHz ÷ CPRD", "37,500 → 37,516 ticks", "500 → 500.213333 µs", "+0.213333 µs per FSM cycle"])
        self.explain("personality", "500 Hz gyro sync", ["PWM1 → TC0 channel 1 ÷ 4", "TIOB1 high on the last cycle", "gyro period: 2,000.853333 µs", "falling edge = FSM boundary"])
        self.divider_cycles()
        self.explain("personality", "Next 50 ms window", ["phase advance ≈ +730 counts", "TIME_BASE: 730 counts", "unwrap → 16,730", "closer to target 6,528"])
        self.explain("personality", "Error shrinks", ["16,730 − 22,528", "= −5,798 counts", "−204 → −181.1875 µs"])
        self.explain("personality", "Hold between measurements", ["no accepted sample", "hold CPRD = 37,516", "leave ∫error unchanged"])
        self.explain("personality", "Fractional period at lock", ["zero drift: 37,498.86 ticks", "alternate 37,498 and 37,499", "one period register", "both syncs move together"])
        self.finish()

    def write_period(self):
        """Expand the PM interface into its register-write and readback path."""
        panel = Rectangle(width=8.7, height=1.6, stroke_color=BLUE,
                          fill_color=BG, fill_opacity=1).move_to([-2.3, -1.8, 0])
        title = label("Personality module · PM register interface", 16, BLUE).move_to([-2.3, -1.2, 0])
        centers = [-5.4, -2.9, 0.2]
        names = ["Orin debugfs", "USB bridge", "SAM-E70 · PWM1"]
        boxes = VGroup(*(Rectangle(width=2.0, height=0.55, stroke_color=TEAL,
                                   fill_color=BG, fill_opacity=1).move_to([x, -2.0, 0])
                         for x in centers))
        names = VGroup(*(label(name, 14, INK).move_to(box)
                         for name, box in zip(names, boxes)))
        ownership = Line(self.highlight.get_bottom(), [-5.4, -1.0, 0], color=BLUE)
        path = VMobject(stroke_color=TEAL, stroke_width=3).set_points_as_corners(
            [[-5.4, -1.6, 0], [-2.9, -1.6, 0], [0.2, -1.6, 0]])
        self.play(FadeIn(panel), FadeIn(title), Create(ownership), FadeIn(boxes), FadeIn(names))
        packet = self.packet("CPRDUPD2 = 37,516", TEAL).move_to(path.get_start())
        self.play(Create(path), FadeIn(packet))
        self.play(MoveAlongPath(packet, path), run_time=2)
        confirmed = self.packet("CPRD2 = 37,516", GREEN).move_to(path.get_end())
        self.play(FadeOut(packet), FadeIn(confirmed))
        self.play(MoveAlongPath(confirmed, path.copy().reverse_points()), run_time=2)
        self.wait(1)
        self.play(*(FadeOut(item) for item in [panel, title, ownership, boxes, names, path, confirmed]))

    def divider_cycles(self):
        """Show the timer counting four FSM cycles and holding high on the last."""
        panel = Rectangle(width=8.7, height=1.7, stroke_color=BLUE,
                          fill_color=BG, fill_opacity=1).move_to([-2.3, -1.9, 0])
        title = label("PWM1 → TC0 / 4 → TIOB1", 18, BLUE).move_to([-2.3, -1.25, 0])
        fsm = label("FSM", 15, TEAL).move_to([-6.1, -1.8, 0])
        gyro = label("gyro", 15, GREEN).move_to([-6.1, -2.4, 0])
        xs = [-5.1 + 1.5 * i for i in range(5)]
        fsm_ticks = VGroup(*(Line([x, -1.95, 0], [x, -1.6, 0], color=TEAL) for x in xs))
        gyro_wave = VMobject(stroke_color=GREEN, stroke_width=3).set_points_as_corners([
            [xs[0], -2.5, 0], [xs[3], -2.5, 0], [xs[3], -2.15, 0],
            [xs[4], -2.15, 0], [xs[4], -2.5, 0],
        ])
        ownership = Line(self.highlight.get_bottom(), [-5.1, -1.05, 0], color=BLUE)
        self.play(*(FadeIn(item) for item in [panel, title, fsm, gyro]), Create(ownership))
        counter = None
        for index, tick in enumerate(fsm_ticks):
            updated = self.packet(f"TC0: {index % 4}", TEAL).move_to([xs[index], -1.45, 0])
            self.play(Create(tick), FadeIn(updated),
                      *([FadeOut(counter)] if counter is not None else []), run_time=0.5)
            counter = updated
        self.play(Create(gyro_wave), run_time=1.5)
        self.wait(1.5)
        self.play(*(FadeOut(item) for item in [panel, title, fsm, gyro, ownership, fsm_ticks, gyro_wave, counter]))
