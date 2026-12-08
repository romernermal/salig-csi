#!/usr/bin/env python3
"""SALIG CSI -- Regional Science and Technology Fair cover pages.

Generates, with no third-party packages, three variants of the cover:

  SALIG_CSI_RSF_Cover.*             identified   -- school, division, region,
                                                    names, adviser
  SALIG_CSI_RSF_Cover_Blind.*       anonymous    -- title + date only
  SALIG_CSI_RSF_Cover_Blind_Named.* semi-anonymous -- researchers named,
                                                    school/division/region and
                                                    adviser withheld

Each variant comes as .docx (edit/submit), .pdf (print/upload) and .png.

Which one to submit:
  * DepEd's RSTF/NSTF research-paper checklist requires the student
    proponents' names and the research adviser on the cover page, so the
    identified version is the normal submission copy.
  * Blind/duplicate copies exist because some regions and SRC panels review
    the manuscript double-blind, and ISEF-based rules forbid student or
    school names on the display board and abstract.
  * The semi-anonymous variant is for a judging copy that may carry the
    researchers' names but not the school, division or adviser. Use it only
    if the fair asks for a nameless copy apart from the researchers.

Edit INFO below, then:  python3 make_cover.py
Letter size (8.5 x 11 in), 1 in margins, Times New Roman 12 pt, centred.
"""

import os
import zipfile
from xml.sax.saxutils import escape

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

INFO = {
    # --- header block (identified copy only; delete any line you do not need) ---
    "republic": "Republic of the Philippines",
    "department": "Department of Education",
    "region": "REGION [REGION NUMBER]",
    "division": "SCHOOLS DIVISION OF [DIVISION]",
    "school": "[SCHOOL NAME]",
    # --- fair ---
    "fair": "REGIONAL SCIENCE AND TECHNOLOGY FAIR",
    "year": "[YEAR]",
    # --- paper ---
    "title": [
        "SALIG CSI: An ESP32-Based Privacy-Preserving Wi-Fi CSI Edge",
        "System for Fall Detection",
    ],
    "researchers": [
        "Rod Winston G. Bacas",
        "Karim Abdul Jabar M. Labrador",
        "Romer Resart R. Nermal",
        "Joesat Ivan D. Paculanan",
    ],
    "adviser": "[NAME OF RESEARCH ADVISER]",
    "date": "[MONTH DD, YYYY]",
}

# Modes: "identified" (everything), "blind" (no identity at all),
#        "blind_named" (researchers only, no school/division/adviser).
def build_blocks(mode="identified"):
    blind = mode in ("blind", "blind_named")

    # Each block: (text, size_pt, bold, space_before_pt, line_height_pt)
    b = [
        (INFO["republic"],   10.5, False,  0, 15),
        (INFO["department"], 11,   False,  0, 15),
    ]
    if not blind:
        b += [
            (INFO["region"],   11, False, 0, 15),
            (INFO["division"], 11, False, 0, 15),
            (INFO["school"],   11, True,  0, 16),
        ]

    b += [
        (INFO["fair"], 12, True, 30, 18),
        (INFO["year"], 12, True,  0, 18),
        ("Research Proposal Entitled", 12, False, 88, 18),
    ]
    b += [(line, 12.5, True, 0 if i else 22, 17)
          for i, line in enumerate(INFO["title"])]

    if mode != "blind":
        b += [("Researchers:", 12, False, 86, 18)]
        b += [(name, 12, False, 0, 20) for name in INFO["researchers"]]

    if mode == "identified":
        b += [
            ("Research Adviser: " + INFO["adviser"], 12, False, 28, 18),
            ("", 6, False, 0, 8),
            ("Date of Submission: " + INFO["date"], 12, False, 0, 18),
        ]
    else:
        b += [("Date of Submission: " + INFO["date"], 12, False, 28, 18)]
    return b


PAGE_W, PAGE_H = 612, 792          # Letter, points
MARGIN = 72                        # 1 inch

VARIANTS = (
    ("SALIG_CSI_RSF_Cover", "identified"),
    ("SALIG_CSI_RSF_Cover_Blind", "blind"),
    ("SALIG_CSI_RSF_Cover_Blind_Named", "blind_named"),
)


# ---------------------------------------------------------------- PDF / PNG
def write_pdf_and_png(base, blocks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = [
        "Times New Roman", "Liberation Serif", "Tinos", "DejaVu Serif"
    ]

    height = sum(b[4] + b[3] for b in blocks)
    y = PAGE_H - MARGIN - max(0, (PAGE_H - 2 * MARGIN - height) / 2)

    fig = plt.figure(figsize=(PAGE_W / 72, PAGE_H / 72))
    for text, size, bold, before, leading in blocks:
        y -= before
        if text:
            fig.text(
                0.5, (y - size) / PAGE_H, text,
                ha="center", va="baseline",
                fontsize=size, fontweight="bold" if bold else "normal",
                color="black",
            )
        y -= leading

    fig.savefig(base + ".pdf", format="pdf")
    fig.savefig(base + ".png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------- DOCX
def docx_paragraph(text, size, bold, before, leading):
    rpr = (
        '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
        'w:cs="Times New Roman"/>'
        + ("<w:b/><w:bCs/>" if bold else "")
        + f'<w:sz w:val="{round(size * 2)}"/><w:szCs w:val="{round(size * 2)}"/>'
    )
    ppr = (
        '<w:pPr><w:spacing w:before="%d" w:after="0" w:line="%d" '
        'w:lineRule="exact"/><w:jc w:val="center"/>'
        '<w:rPr>%s</w:rPr></w:pPr>'
        % (round(before * 20), round(leading * 20), rpr)
    )
    run = f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r>'
    return f"<w:p>{ppr}{run}</w:p>"


def write_docx(base, blocks):
    body = "".join(docx_paragraph(*b) for b in blocks)
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}"
        '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" '
        'w:header="720" w:footer="720" w:gutter="0"/></w:sectPr>'
        "</w:body></w:document>"
    )

    styles = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:docDefaults><w:rPrDefault><w:rPr>"
        '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'
        '<w:sz w:val="24"/><w:szCs w:val="24"/>'
        "</w:rPr></w:rPrDefault><w:pPrDefault><w:pPr>"
        '<w:spacing w:after="0" w:line="240" w:lineRule="auto"/>'
        "</w:pPr></w:pPrDefault></w:docDefaults>"
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal">'
        '<w:name w:val="Normal"/><w:qFormat/></w:style></w:styles>'
    )

    core = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<cp:coreProperties '
        'xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/">'
        f"<dc:title>{escape(' '.join(INFO['title']))}</dc:title>"
        f"<dc:subject>{escape(INFO['fair'])}</dc:subject>"
        "<dc:creator>SALIG CSI</dc:creator>"
        "</cp:coreProperties>"
    )

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
        "</Types>"
    )

    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
        "</Relationships>"
    )

    doc_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        "</Relationships>"
    )

    with zipfile.ZipFile(base + ".docx", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", document)
        z.writestr("word/styles.xml", styles)
        z.writestr("word/_rels/document.xml.rels", doc_rels)
        z.writestr("docProps/core.xml", core)


if __name__ == "__main__":
    for base, mode in VARIANTS:
        path = os.path.join(OUT_DIR, base)
        blocks = build_blocks(mode)
        write_pdf_and_png(path, blocks)
        write_docx(path, blocks)
        for ext in (".docx", ".pdf", ".png"):
            print(f"{base + ext:38} {os.path.getsize(path + ext):>7} bytes")
