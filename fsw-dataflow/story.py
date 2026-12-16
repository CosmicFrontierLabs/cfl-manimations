"""Animate the process layout from aperture1-fsw @ 8d2c22758ff9220e466f88cd78539813a3166846.

Canonical geometry and labels: docs/plans/figures/fsw-architecture.svg.
Inkscape outlines the original text and raster-caches the static figure. Routes
select existing SVG polylines, including the camera-claim and command buses.
"""
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
from manim import (
    Scene, ImageMobject, VGroup, RoundedRectangle, VMobject, Line,
    FadeIn, FadeOut, Create, MoveAlongPath, TransformMatchingShapes,
    BackgroundRectangle, DOWN, config,
)

# Manim adds the scene directory; shared helpers live at the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from textkit import ui_text

BG = "#1a1b26"
INK = "#c0caf5"
BLUE = "#7aa2f7"
GREEN = "#9ece6a"
TEAL = "#7dcfff"
PURPLE = "#bb9af7"
ORANGE = "#e0af68"
RED = "#f7768e"
config.background_color = BG

FIGURE = Path(__file__).parent / "figures/fsw-architecture.svg"
NS = {"svg": "http://www.w3.org/2000/svg"}
# Rectangle origins identify the canonical process and hardware boxes.
NODES = {
    "gyro": (230, 100), "fsm": (50, 100), "camera_a": (470, 100),
    "camera_b": (630, 100), "stabilization": (50, 200),
    "astrometric": (450, 200), "science": (810, 200),
    "personality": (50, 440), "conductor": (450, 440),
    "xcomm": (810, 440), "comms": (450, 650), "spacecraft": (450, 960),
    "gyro_pub": (130.2, 340),
}
ROUTES = {
    "gyro": "310,150 310,200",
    "fsm": "130,150 130,200",
    "gyro_fsm": "410,290 450,290",
    "phase": "130,370 130,440",
    "attitude": "770,330 790,330 790,680 770,680",
    "spacecraft": "610,800 610,960",
    "state": "560,650 560,590",
    "hint": "560,440 560,405|560,405 560,370",
    "camera_guide": "540,150 540,175|340,175 990,175|340,175 340,200",
    "camera_plate": "700,150 700,175|340,175 990,175|610,175 610,200",
}


def label(value, size=22, color=INK):
    return ui_text(value, font_size=size, color=color)


class FlowScene(Scene):
    """Keep the original layout fixed while values travel through its links."""

    def point(self, x, y):
        return np.array([-7 + x * self.scale, (575 - y) * self.scale, 0])

    def opening(self, number, title):
        self.scale = 9.3 / 1500
        self.root = ET.parse(FIGURE).getroot()
        outlined = Path("media/architecture-outlined.svg")
        outlined.parent.mkdir(exist_ok=True)
        if not outlined.exists() or outlined.stat().st_mtime < FIGURE.stat().st_mtime:
            subprocess.run([
                "inkscape", str(FIGURE), "--export-text-to-path", "--export-plain-svg",
                "--export-type=svg", f"--export-filename={outlined}",
            ], check=True, capture_output=True)
        image = Path("media/architecture-layout.png")
        if not image.exists() or image.stat().st_mtime < outlined.stat().st_mtime:
            subprocess.run([
                "inkscape", str(outlined), "--export-type=png", "--export-width=2250",
                f"--export-filename={image}",
            ], check=True, capture_output=True)
        board = ImageMobject(str(image)).set_width(9.3).move_to(self.point(750, 575))
        self.add(board)
        self.wait(1.5)
        self.add(label(f"FLOW {number}", 18, TEAL).move_to([4.65, 3.25, 0]))
        title_text = label(title, 25)
        if title_text.width > 3.7:
            title_text.scale_to_fit_width(3.7)
        self.add(title_text.move_to([4.65, 2.7, 0]))
        self.current = None
        self.highlight = None
        self.leader = None

    def node_outline(self, node):
        origin = NODES[node]
        rect = next(element for element in self.root.findall("svg:rect", NS)
                    if (float(element.get("x")), float(element.get("y"))) == origin)
        width, height = float(rect.get("width")), float(rect.get("height"))
        color = rect.get("stroke")
        if color == "#565f89":
            color = BLUE
        center = self.point(origin[0] + width / 2, origin[1] + height / 2)
        return RoundedRectangle(
            width=width * self.scale, height=height * self.scale,
            corner_radius=float(rect.get("rx")) * self.scale,
            stroke_color=color, stroke_width=4,
        ).move_to(center)

    def explain(self, node, heading, lines, morph_line=None):
        highlight = self.node_outline(node)
        color = highlight.get_stroke_color()
        heading_text = label(heading, 24, color)
        values = VGroup(*(label(line, 22) for line in lines)).arrange(DOWN, buff=0.24)
        content = VGroup(heading_text, values).arrange(DOWN, buff=0.4)
        if content.width > 3.7:
            content.scale_to_fit_width(3.7)
        content.move_to([4.65, 0.9, 0])
        leader = Line(highlight.get_right(), [2.65, 0.9, 0], color=color, stroke_width=1.4)
        if self.current is None:
            self.play(Create(highlight), FadeIn(content), Create(leader))
        else:
            transitions = [FadeOut(self.current), FadeIn(content)]
            if morph_line is not None:
                old_line, new_line = morph_line
                transitions = [
                    FadeOut(self.current[0]), FadeIn(content[0]),
                    *(FadeOut(line) for index, line in enumerate(self.current[1])
                      if index != old_line),
                    *(FadeIn(line) for index, line in enumerate(content[1])
                      if index != new_line),
                    TransformMatchingShapes(self.current[1][old_line], content[1][new_line]),
                ]
            self.play(FadeOut(self.highlight), FadeOut(self.leader), Create(highlight),
                      Create(leader), *transitions)
        self.current, self.highlight, self.leader = content, highlight, leader
        self.wait(1.7)

    def route_path(self, route, reverse=False):
        keys = ROUTES[route].split("|")
        elements = [next(element for element in self.root.findall("svg:polyline", NS)
                         if element.get("points") == key) for key in keys]
        points = [tuple(map(float, pair.split(","))) for pair in keys[0].split()]
        for index, key in enumerate(keys[1:], start=1):
            segment = [tuple(map(float, pair.split(","))) for pair in key.split()]
            if route.startswith("camera") and index == 1:
                # Traverse only the bus section between the two existing drops.
                target = tuple(map(float, keys[2].split()[0].split(",")))
                points.append(target)
            elif route.startswith("camera") and index == 2:
                points.extend(segment[1:])
            else:
                points.extend(segment[1:])
        if reverse:
            points.reverse()
        color = elements[0].get("stroke")
        return VMobject(stroke_color=color, stroke_width=5).set_points_as_corners(
            [self.point(x, y) for x, y in points])

    def packet(self, text, color):
        payload = label(text, 13, color)
        payload.add_to_back(BackgroundRectangle(payload, color=BG, fill_opacity=1, buff=0.05))
        return payload

    def transfer(self, route, text, reverse=False):
        path = self.route_path(route, reverse)
        payload = self.packet(text, path.get_stroke_color())
        payload.move_to(path.get_start())
        self.play(Create(path), FadeIn(payload), run_time=0.5)
        self.play(MoveAlongPath(payload, path), run_time=1.8)
        self.play(FadeOut(payload), FadeOut(path), run_time=0.3)

    def publish_gyro_fsm(self):
        """Copy one PUB packet onto both drawn subscriber links simultaneously."""
        paths = [self.route_path(route) for route in ("gyro_fsm", "phase")]
        payload = self.packet("gyro + FSM", GREEN)
        payload.move_to(self.node_outline("gyro_pub").get_center())
        self.play(FadeIn(payload))
        self.wait(0.7)
        copies = [payload, payload.copy()]
        self.add(copies[1])
        self.play(*(packet.animate.move_to(path.get_start())
                    for packet, path in zip(copies, paths)), run_time=0.8)
        self.play(*(Create(path) for path in paths), run_time=0.4)
        self.play(*(MoveAlongPath(packet, path) for packet, path in zip(copies, paths)),
                  run_time=2.2)
        self.play(*(Create(self.node_outline(node))
                    for node in ("astrometric", "personality")), run_time=0.5)
        self.wait(2)
        self.play(*(FadeOut(item) for item in [*copies, *paths]), run_time=0.3)

    def finish(self):
        self.wait(2)
