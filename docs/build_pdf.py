#!/usr/bin/env python3
"""
Compile Q-MatGen_Engineering_Interview_Guide.md into a styled PDF.

Two engines:

  pandoc      Best typography and complete LaTeX support (cases, aligned,
              operatorname, ...). Needs `pandoc` + a TeX engine on PATH.

  weasyprint  Pure-pip, no system TeX. Markdown -> HTML -> PDF, with each
              equation rendered to SVG by matplotlib's mathtext and inlined
              as a data URI. mathtext covers a large but not complete LaTeX
              subset; anything it rejects degrades to styled monospace rather
              than failing the build.

Usage:
    python docs/build_pdf.py                      # auto: pandoc if present
    python docs/build_pdf.py --engine weasyprint
    python docs/build_pdf.py --engine pandoc
    python docs/build_pdf.py -i in.md -o out.pdf

Install (weasyprint path):
    pip install weasyprint markdown matplotlib pygments
"""

from __future__ import annotations

import argparse
import base64
import io
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_MD = HERE / "Q-MatGen_Engineering_Interview_Guide.md"
DEFAULT_PDF = HERE / "Q-MatGen_Engineering_Interview_Guide.pdf"


# ─────────────────────────────────────────────────────────────────────────────
# Engine 1: pandoc
# ─────────────────────────────────────────────────────────────────────────────

def build_with_pandoc(md_path: Path, pdf_path: Path) -> bool:
    if not shutil.which("pandoc"):
        print("[pandoc] not found on PATH")
        return False

    engines = ["xelatex", "pdflatex", "lualatex", "tectonic", "wkhtmltopdf"]
    engine = next((e for e in engines if shutil.which(e)), None)
    if engine is None:
        print(f"[pandoc] no PDF engine found (tried: {', '.join(engines)})")
        return False

    cmd = [
        "pandoc", str(md_path), "-o", str(pdf_path),
        f"--pdf-engine={engine}",
        "--toc", "--toc-depth=3",
        "--highlight-style=tango",
        "-V", "geometry:margin=2.2cm",
        "-V", "fontsize=10pt",
        "-V", "colorlinks=true",
        "-V", "linkcolor=RoyalBlue",
        "-V", "documentclass=article",
    ]
    print(f"[pandoc] engine={engine}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[pandoc] failed:\n{result.stderr[:2000]}")
        return False
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Engine 2: weasyprint (pure Python)
# ─────────────────────────────────────────────────────────────────────────────

# Placeholders must survive Markdown processing untouched: no underscores,
# no asterisks, no characters Markdown treats as markup.
_PLACEHOLDER = "ZQMATHTOKENZ{}ZENDZ"
_PLACEHOLDER_RE = re.compile(r"ZQMATHTOKENZ(\d+)ZENDZ")

# Fenced blocks, indented-in-list fences, and inline code — protected from the
# math scanner so that a `$` inside a shell snippet is never treated as math.
_CODE_RE = re.compile(
    r"(?P<fence>^[ \t]*(?P<ticks>`{3,}|~{3,})[^\n]*\n.*?^[ \t]*(?P=ticks)[ \t]*$)"
    r"|(?P<inline>`+[^`\n]+?`+)",
    re.DOTALL | re.MULTILINE,
)

_DISPLAY_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
# Inline: no leading/trailing space inside, and not adjacent to another $.
_INLINE_RE = re.compile(r"(?<!\$)\$(?!\s)([^\$\n]+?)(?<!\s)\$(?!\$)")


def _render_math_svg(latex: str, display: bool, fontsize: int):
    """Render one LaTeX string to (data_uri, depth_px) or None on failure."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import mathtext

    body = latex.strip()
    if not body:
        return None

    buf = io.BytesIO()
    try:
        # Newer matplotlib returns the depth below baseline; older returns None.
        depth = mathtext.math_to_image(
            f"${body}$", buf, dpi=200, format="svg",
            fontsize=fontsize + (2 if display else 0),
        )
    except Exception:
        return None

    data = buf.getvalue()
    if not data:
        return None

    uri = "data:image/svg+xml;base64," + base64.b64encode(data).decode("ascii")
    try:
        depth_px = float(depth)
    except (TypeError, ValueError):
        depth_px = 0.0
    return uri, depth_px


def _escape(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def _substitute_math(md_text: str, fontsize: int) -> tuple[str, list[str], int, int]:
    """Replace math spans with placeholders. Returns (text, html_fragments, ok, failed)."""
    fragments: list[str] = []
    stats = {"ok": 0, "failed": 0}

    def emit(latex: str, display: bool) -> str:
        rendered = _render_math_svg(latex, display, fontsize)
        if rendered is None:
            stats["failed"] += 1
            cls = "math-raw-display" if display else "math-raw-inline"
            html = f'<code class="{cls}">{_escape(latex.strip())}</code>'
        else:
            stats["ok"] += 1
            uri, depth = rendered
            if display:
                html = f'<span class="math-display"><img src="{uri}" alt=""></span>'
            else:
                style = f' style="vertical-align:-{depth:.1f}px"' if depth else ""
                html = f'<img class="math-inline" src="{uri}" alt=""{style}>'
        fragments.append(html)
        return _PLACEHOLDER.format(len(fragments) - 1)

    def scan_prose(chunk: str) -> str:
        chunk = _DISPLAY_RE.sub(lambda m: emit(m.group(1), True), chunk)
        chunk = _INLINE_RE.sub(lambda m: emit(m.group(1), False), chunk)
        return chunk

    out, cursor = [], 0
    for m in _CODE_RE.finditer(md_text):
        out.append(scan_prose(md_text[cursor:m.start()]))
        out.append(m.group(0))          # code preserved verbatim
        cursor = m.end()
    out.append(scan_prose(md_text[cursor:]))

    return "".join(out), fragments, stats["ok"], stats["failed"]


CSS = """
@page { size: A4; margin: 18mm 16mm 20mm 16mm;
        @bottom-center { content: counter(page); font: 8pt "DejaVu Sans", sans-serif; color:#888; } }
body { font-family: "DejaVu Serif", Georgia, serif; font-size: 9.5pt; line-height: 1.5; color: #1a1a1a; }
h1 { font-family: "DejaVu Sans", sans-serif; font-size: 20pt; margin: 0 0 .4em; color:#111;
     border-bottom: 2.5px solid #2a4d8f; padding-bottom: .25em; }
h2 { font-family: "DejaVu Sans", sans-serif; font-size: 14pt; margin: 1.5em 0 .4em; color:#2a4d8f;
     border-bottom: 1px solid #d0d7e5; padding-bottom: .15em; page-break-after: avoid; }
h3 { font-family: "DejaVu Sans", sans-serif; font-size: 11.5pt; margin: 1.1em 0 .3em; color:#333;
     page-break-after: avoid; }
h4 { font-family: "DejaVu Sans", sans-serif; font-size: 10pt; margin: .9em 0 .25em; color:#444; }
p { margin: .45em 0; text-align: justify; }
strong { color: #111; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.2pt;
       background: #f4f5f7; padding: .1em .32em; border-radius: 3px; }
pre { background: #f7f8fa; border: 1px solid #e2e5ea; border-left: 3px solid #2a4d8f;
      border-radius: 4px; padding: .7em .9em; overflow-x: auto; page-break-inside: avoid; }
pre code { background: none; padding: 0; font-size: 7.8pt; line-height: 1.35; }
table { border-collapse: collapse; width: 100%; margin: .8em 0; font-size: 8.2pt;
        page-break-inside: avoid; }
th { background: #2a4d8f; color: #fff; font-family: "DejaVu Sans", sans-serif;
     padding: .42em .55em; text-align: left; font-weight: 600; }
td { border: 1px solid #dde1e8; padding: .38em .55em; vertical-align: top; }
tr:nth-child(even) td { background: #fafbfc; }
blockquote { border-left: 3px solid #b8c4d9; background: #f8fafc; margin: .8em 0;
             padding: .55em 1em; color: #2c3440; page-break-inside: avoid; }
hr { border: none; border-top: 1px solid #dde1e8; margin: 1.6em 0; }
ul, ol { margin: .45em 0; padding-left: 1.5em; }
li { margin: .18em 0; }
.math-display { display: block; text-align: center; margin: .85em 0; page-break-inside: avoid; }
.math-display img { max-width: 100%; height: auto; }
.math-inline { vertical-align: middle; max-height: 1.35em; }
.math-raw-inline { background:#fff6e5; border:1px solid #f0d9a8; color:#7a5c17; }
.math-raw-display { display:block; text-align:center; background:#fff6e5;
                    border:1px solid #f0d9a8; color:#7a5c17; padding:.5em; margin:.8em 0; }
a { color: #2a4d8f; text-decoration: none; }
"""


def build_with_weasyprint(md_path: Path, pdf_path: Path, fontsize: int = 11) -> bool:
    try:
        import markdown
        from weasyprint import HTML
    except ImportError as e:
        print(f"[weasyprint] missing dependency: {e.name}")
        print("             pip install weasyprint markdown matplotlib pygments")
        return False

    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("[weasyprint] matplotlib is required to render equations")
        print("             pip install matplotlib")
        return False

    raw = md_path.read_text(encoding="utf-8")
    staged, fragments, ok, failed = _substitute_math(raw, fontsize)
    print(f"[weasyprint] equations: {ok} rendered, {failed} passed through as raw LaTeX")

    extensions = ["extra", "sane_lists", "toc", "admonition"]
    try:
        html_body = markdown.markdown(staged, extensions=extensions + ["codehilite"])
    except Exception:
        html_body = markdown.markdown(staged, extensions=extensions)

    # Restore rendered math after Markdown has run.
    html_body = _PLACEHOLDER_RE.sub(lambda m: fragments[int(m.group(1))], html_body)

    doc = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>Q-MatGen Engineering &amp; Interview Guide</title>"
        f"<style>{CSS}</style></head><body>{html_body}</body></html>"
    )
    HTML(string=doc, base_url=str(md_path.parent)).write_pdf(str(pdf_path))
    return True


# ─────────────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", type=Path, default=DEFAULT_MD)
    ap.add_argument("-o", "--output", type=Path, default=DEFAULT_PDF)
    ap.add_argument("--engine", choices=["auto", "pandoc", "weasyprint"], default="auto")
    ap.add_argument("--fontsize", type=int, default=11,
                    help="base point size for rendered equations (weasyprint)")
    args = ap.parse_args()

    if not args.input.exists():
        print(f"ERROR: {args.input} not found")
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.engine == "pandoc":
        order = [build_with_pandoc]
    elif args.engine == "weasyprint":
        order = [lambda i, o: build_with_weasyprint(i, o, args.fontsize)]
    else:
        order = [build_with_pandoc, lambda i, o: build_with_weasyprint(i, o, args.fontsize)]

    for build in order:
        if build(args.input, args.output):
            size_kb = args.output.stat().st_size / 1024
            print(f"\n  PDF written: {args.output}  ({size_kb:.0f} KB)")
            return 0

    print("\nERROR: no engine succeeded.")
    print("  pip install weasyprint markdown matplotlib pygments")
    print("  ...or install pandoc + a TeX engine (xelatex / tectonic).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
