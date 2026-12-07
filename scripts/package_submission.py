#!/usr/bin/env python3
"""Build the submission bundle in dist/: final PDF, Overleaf zip, and code zip."""

from __future__ import annotations

import os
import shutil
import subprocess
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
PAP_PDF = os.path.join(os.path.dirname(ROOT), "submission_bundle_concise", "cs329h_plan_concise_gilbgao1.pdf")
SKIP_DIRS = {"data", "results", "dist", "__pycache__", ".venv"}
SKIP_EXT = {".aux", ".log", ".bbl", ".blg", ".out", ".pdf", ".pyc"}


def main() -> None:
    dist = os.path.join(ROOT, "dist")
    os.makedirs(dist, exist_ok=True)
    main_pdf = os.path.join(ROOT, "paper", "main.pdf")
    out_pdf = os.path.join(dist, "cs329h_final_gilbgao1.pdf")
    if os.path.exists(PAP_PDF) and shutil.which("pdfunite"):
        subprocess.run(["pdfunite", main_pdf, PAP_PDF, out_pdf], check=True)
    else:
        shutil.copy2(main_pdf, out_pdf)
    with zipfile.ZipFile(os.path.join(dist, "cs329h_care_code.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(ROOT):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            for f in sorted(files):
                if os.path.splitext(f)[1] in SKIP_EXT:
                    continue
                p = os.path.join(root, f)
                z.write(p, os.path.join("care_code", os.path.relpath(p, ROOT)))
        judge_dir = os.path.join(ROOT, "data", "judge")
        if os.path.isdir(judge_dir):
            for f in sorted(os.listdir(judge_dir)):
                if f.startswith("scores_") and f.endswith(".jsonl"):
                    p = os.path.join(judge_dir, f)
                    z.write(p, os.path.join("care_code", "data", "judge", f))
    with zipfile.ZipFile(os.path.join(dist, "cs329h_final_overleaf.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("main.tex", "references.bib", "neurips_2025.sty"):
            z.write(os.path.join(ROOT, "paper", f), f)
        gen = os.path.join(ROOT, "paper", "generated")
        for f in sorted(os.listdir(gen)):
            z.write(os.path.join(gen, f), os.path.join("generated", f))
    for f in sorted(os.listdir(dist)):
        print(f, os.path.getsize(os.path.join(dist, f)))


if __name__ == "__main__":
    main()
