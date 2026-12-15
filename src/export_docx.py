"""Convert the Markdown report to a standard DOCX using LibreOffice."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import mistune

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
SOURCE = REPORT / "Group1_CDS3400_Project.md"
HTML = REPORT / "Group1_CDS3400_Project.html"
ODT = REPORT / "Group1_CDS3400_Project.odt"
DOCX = REPORT / "Group1_CDS3400_Project.docx"
PDF = REPORT / "Group1_CDS3400_Project.pdf"


def main() -> None:
    office = shutil.which("libreoffice") or shutil.which("soffice")
    if office is None:
        raise SystemExit("LibreOffice is required to create the Word report.")

    body = mistune.create_markdown(plugins=["table"])(SOURCE.read_text(encoding="utf-8"))
    html = (
        '<!doctype html><html><head><meta charset="utf-8">'
        "<style>body{font-family:Arial,sans-serif;font-size:11pt;line-height:1.35}"
        "table{border-collapse:collapse}th,td{border:1px solid #777;padding:5px}"
        "pre{white-space:pre-wrap;background:#f3f3f3;padding:8px}"
        "h1,h2{color:#16395b}</style></head><body>" + body + "</body></html>"
    )
    HTML.write_text(html, encoding="utf-8")
    subprocess.run([office, "--headless", "--convert-to", "odt", "--outdir", str(REPORT), str(HTML)], check=True)
    subprocess.run([office, "--headless", "--convert-to", "docx", "--outdir", str(REPORT), str(ODT)], check=True)
    subprocess.run([office, "--headless", "--convert-to", "pdf", "--outdir", str(REPORT), str(DOCX)], check=True)
    HTML.unlink(missing_ok=True)
    ODT.unlink(missing_ok=True)
    print(f"Wrote {DOCX} and {PDF}")


if __name__ == "__main__":
    main()
