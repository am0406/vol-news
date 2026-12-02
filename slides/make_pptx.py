"""slides/presentation.pptx: an editable PowerPoint copy of slides/presentation.tex.

The deck is compiled once more with XeLaTeX, which sets it in Arial (presentation.tex's fontspec branch), because
LibreOffice sizes each text box with the PDF's font, and pdflatex's Nimbus Sans is not installed here, so the
boxes came out too narrow for any real font. LibreOffice then imports that PDF (every text line becomes an editable text box, shapes stay shapes, the figures stay
images). The slides keep Beamer's size, 16 x 9 cm: scaling the PDF first makes LibreOffice keep the old text-box
widths, so lines wrap; to enlarge, use PowerPoint's Design > Slide Size with "scale". The few math runs (Computer
Modern) are then set to Arial too; their symbols (minus, arrows, root, daggers) are already Unicode. Speaker notes are not carried over by the PDF import: they are in presentation_notes.pdf. Run from the repo
root:

  .venv/bin/python slides/make_pptx.py
"""
import os
import re
import subprocess
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLIDES = os.path.join(ROOT, 'slides')
OUT = os.path.join(ROOT, 'slides', 'presentation.pptx')


def xelatex_pdf(outdir):
    """presentation.tex compiled with XeLaTeX (Arial) into outdir, twice for the progress bar."""
    for _ in range(2):
        subprocess.run(['xelatex', '-interaction=nonstopmode', '-halt-on-error', f'-output-directory={outdir}',
                        'presentation.tex'], cwd=SLIDES, check=True, capture_output=True)
    return os.path.join(outdir, 'presentation.pdf')


def pdf_to_pptx(pdf, outdir):
    """LibreOffice's PDF import, then its PowerPoint export; a private profile keeps it off the user's settings."""
    profile = 'file://' + os.path.join(outdir, 'lo-profile')
    subprocess.run(['soffice', f'-env:UserInstallation={profile}', '--headless', '--infilter=impress_pdf_import',
                    '--convert-to', 'pptx', '--outdir', outdir, pdf], check=True, capture_output=True)
    return os.path.join(outdir, os.path.splitext(os.path.basename(pdf))[0] + '.pptx')


def set_fonts(src, dst, font='Arial'):
    """Copy the deck, setting every typeface in the slide, layout and master XML to `font`."""
    n = 0
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, 'w', zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.startswith('ppt/slide') and item.filename.endswith('.xml'):
                text, k = re.subn(r'typeface="[^"+][^"]*"', f'typeface="{font}"', data.decode('utf-8'))
                data, n = text.encode('utf-8'), n + k
            zout.writestr(item, data)
    return n


def main():
    with tempfile.TemporaryDirectory() as tmp:
        raw = pdf_to_pptx(xelatex_pdf(tmp), os.path.join(tmp, 'pptx'))
        n = set_fonts(raw, OUT)
    with zipfile.ZipFile(OUT) as z:
        slides = [f for f in z.namelist() if re.fullmatch(r'ppt/slides/slide\d+\.xml', f)]
    print(f'{OUT}: {len(slides)} slides, {n} font settings set to Arial')


if __name__ == '__main__':
    main()
