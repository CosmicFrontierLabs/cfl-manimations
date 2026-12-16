"""Render every registered data-flow scene with the same Manim quality."""
import argparse
import subprocess
from pathlib import Path

SCENES = [
    ("gyro_los.py", "GyroToLos"),
    ("fgs_fusion.py", "FgsFusion"),
    ("astrometry_ad.py", "AstrometryToAd"),
    ("spacecraft_hint.py", "SpacecraftToHint"),
    ("gyro_phase_clock.py", "GyroPhaseClock"),
]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality", choices=("l", "m", "h"), default="m")
    args = parser.parse_args()
    for module, scene in SCENES:
        script = Path(__file__).resolve().parent / module
        subprocess.run(["manim", f"-q{args.quality}", str(script), scene], check=True)
