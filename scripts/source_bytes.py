"""Measure checked-in source files by suffix, independent of hosted indexing."""

import argparse
import subprocess
from collections import Counter
from pathlib import Path

TYPES = {
    ".go": ("Go", "#087e91"),
    ".py": ("Python", "#3259a5"),
    ".java": ("Java", "#a15616"),
    ".rs": ("Rust", "#a23b54"),
    ".sql": ("SQL", "#6449a0"),
    ".sh": ("Shell", "#3c7455"),
    ".js": ("JavaScript", "#965c04"),
    ".css": ("CSS", "#7056bb"),
    ".html": ("HTML", "#b44134"),
}


def inventory():
    totals = Counter()
    for path in subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0"):
        source = Path(path)
        if source.suffix in TYPES and source.is_file():
            totals[source.suffix] += source.stat().st_size
    return totals


def plot(totals):
    height = 52 + 30 * ((len(totals) + 2) // 3)
    items = totals.most_common()
    total = sum(totals.values())
    if not total:
        raise ValueError("no tracked source files")
    legend = ", ".join(f"{TYPES[k][0]} {n:,} bytes" for k, n in items)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {height}" role="img">',
        f"<title>Tracked source bytes including tests. {legend}.</title>",
        f'<rect width="760" height="{height}" rx="7" fill="#f3f6f9"/>',
    ]
    left = 16.0
    for i, (k, n) in enumerate(items):
        name, color = TYPES[k]
        width = n / total * 728
        svg.append(
            f'<rect x="{left:.3f}" y="15" width="{width:.3f}" height="12" fill="{color}"/>'
        )
        left += width
        x = 16 + (i % 3) * 244
        y = 51 + i // 3 * 30
        svg.append(f'<circle cx="{x + 6}" cy="{y - 4}" r="5" fill="{color}"/>')
        svg.append(
            f'<text x="{x + 18}" y="{y + 1}" font-family="system-ui,sans-serif" font-size="15" fill="#152938">{name} · {n:,} B</text>'
        )
    return "\n".join(svg + ["</svg>"]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="fail if the chart is stale"
    )
    args = parser.parse_args()
    target = Path("docs/source-bytes.svg")
    body = plot(inventory())
    if args.check:
        if target.read_text() != body:
            raise SystemExit("refresh with python scripts/source_bytes.py")
    else:
        target.write_text(body)


if __name__ == "__main__":
    main()
