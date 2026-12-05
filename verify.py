"""Run all six standalone computational checks."""

from pathlib import Path
from subprocess import run
from sys import executable

ROOT = Path(__file__).resolve().parent
PAPERS = ("01", "02", "03", "04", "05", "06")


def main():
    for paper in PAPERS:
        print(f"Paper {paper}", flush=True)
        run([executable, "-I", "-B", str(ROOT / "replay" / f"{paper}.py")],
            cwd=ROOT, timeout=5, check=True)
    print("Verified 01 02 03 04 05 06")


if __name__ == "__main__":
    main()
