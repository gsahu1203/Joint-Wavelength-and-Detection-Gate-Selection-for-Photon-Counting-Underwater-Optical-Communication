"""Build editable numbered equations, study tables and publication figures."""
import csv
import json
import re
import subprocess

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

from formatting import TITLE, equation_table, no_split, style_doc
from optics import ROOT, DATA

OUT = ROOT / "output"
QA = ROOT / "qa"
BASENAME = "Joint_Wavelength_Gate_UWOC_Manuscript"
META = json.loads((ROOT / "refs/references.json").read_text())
REG = ("ordinary", "cdom", "sediment", "ambient", "timing", "two_path")
NAMES = ("Ordinary", "High CDOM", "Sediment", "Bright ambient", "Timing shift", "Second return")

CAPTIONS = [
    "Single-aperture underwater optical link and block-level timing. (a) Three candidate optical wavelengths share the path and are used one at a time. Delayed light and ambient photons can enter the same receiver aperture. (b) The controller acquires wide first-arrival pilots, sets one wavelength–gate pair and holds it for the OOK payload. Timing is schematic.",
    "Gate-width diagnostic. (a) Known-channel raw BER for a 25 m, 490 nm link with a gate starting at −1.1 ns. The markers give the best width on the plotted grid at each ambient rate. (b) The local information boundary of Eq. (11), expressed in terms of the OFF-state firing probability. This panel assumes a single pulse and known background.",
    "First-arrival pile-up in one simulated 490 nm ordinary-link pilot record. The top panel compares the raw and corrected net counts with the true integrated incident signal in each bin. The record was chosen for its no-hit fraction nearest 0.16. The bottom panel reports the fraction of trials still at risk at the start of each bin.",
    "Inference flowchart. Pilot inversion determines a prompt-plus-tail estimate at each wavelength. The physical branch scores all 63 actions using the fitted occupancy model. The optional three-qubit branch uses the measured and fitted features to adjust the risk before applying the common count decision.",
    "Known-channel controlled sweep at 25.5 m. (a) Selected wavelength across CDOM absorption and 490 nm ambient scale. The white contour separates gates of width at most 2.5 ns from wider gates, with narrow gates predominantly above the contour. Blue appears in the legend as a candidate. (b) Energy-first BER minus joint BER, using the same known channel for both selectors.",
    "Per-link errors of energy-first and joint physical selection in the bright-ambient and sediment tests. Each small point represents one of 576 held-out links, and the diamond denotes the mean pair. Points below the equality line favour joint selection.",
    "Selected wavelength and gate-width shares in the bright-ambient and sediment tests. Tiles report rounded percentages over links, pooled across three seeds for the hybrid. Each three-row group sums to 100% before rounding. Row labels are wavelengths in nm. Gate start is marginalised.",
    "Mean selection regret on independent pilot-budget links in ambient light and sediment. Each curve uses the same 384 optical links at each budget within its regime. Dark exposures per wavelength increase from 5 to 20 and 60 in step with the lit exposures. Regret is relative to the best action with the same budget-specific fitted count rules.",
]


def make_tables():
    metric = pd.read_csv(DATA / "metrics.csv").groupby(["regime", "method"]).mean(numeric_only=True)
    contrasts = pd.read_csv(DATA / "paired.csv").set_index(["regime", "method", "baseline"])
    methods = [
        ("fixed", "Validation-selected fixed pair"), ("wavelength", "Wavelength only, common gate"),
        ("blue", "455 nm, adaptive gate"), ("green", "525 nm, adaptive gate"),
        ("wide", "Adaptive colour, 12 ns gate"), ("sequential", "Energy-first selection"),
        ("raw", "Raw first-count ablation"), ("independent", "Independent timing fit"),
        ("memoryless", "No explicit symbol history"), ("physics", "Joint physical selection"),
        ("hybrid", "Hybrid correction"), ("dense", "Matched dense correction"),
        ("fourier", "Matched Fourier correction"), ("separable", "Separable circuit correction"),
        ("same_rule_oracle", "Same-rule action oracle"), ("bayes_oracle", "Known-channel oracle"),
    ]
    ber = [[label] + [f"{100 * metric.loc[(r, k), 'ber']:.2f}" for r in REG] for k, label in methods]

    def signed(value):
        points = 100 * value
        if abs(points) < 0.005:
            return "0.00"
        return f"{points:+.2f}".replace("-", "−")

    def interval(row):
        return f"{signed(row.delta)} [{signed(row.lo)}, {signed(row.hi)}]"

    comparisons = [("physics", "sequential"), ("physics", "raw"), ("hybrid", "physics"), ("hybrid", "dense")]
    paired = [[name] + [interval(contrasts.loc[(regime, a, b)]) for a, b in comparisons]
              for regime, name in zip(REG, NAMES)]

    return {
        "literature": (
            "Table 1. Related work and the comparison addressed here",
            ["Research direction", "Established capability", "Comparison in this study"],
            [
                ["Spectral adaptation [@adaptive, @nlosopt, @wdm]", "Wavelength diversity or selection responds to water-dependent transmission.", "Rank one wavelength and a physical detection gate together under matched emitted energy."],
                ["Photon-counting links and gates [@halfduplex, @timegate, @tcpa]", "SPAD detection and time gating support weak-light links, imaging and background rejection.", "Quantify when more signal collection increases the count decision error."],
                ["Pile-up and arrival statistics [@coates, @spadstat, @pileup]", "First-event records can be corrected using the number of remaining trials.", "Carry pilot censoring through to a hardware action and test its effect on BER."],
                ["Learned receivers and feature maps [@cnn, @cnrr, @qbenchmark]", "Learned processing can address channel effects. Circuit encoding determines available features.", "Isolate any benefit of a bounded three-qubit correction using matched classical controls."],
            ], [50, 60, 64]),
        "algorithm": (
            None, ["Step", "Operation", "Output"],
            [
                ["1", "Capture lit first-arrival histograms and dark occupancies at 455, 490 and 525 nm.", "Six pilot summaries"],
                ["2", "Invert the pilot risk sets and subtract the corrected dark contribution.", "Net bin means and their fit weights"],
                ["3", "Profile common timing and fit independent nonnegative prompt and scattered terms.", "Effective impulse response at each colour"],
                ["4", "Integrate each gate, build the count mixtures and compute MAP decisions and BER.", "Physical scores and rules for all 63 actions"],
                ["5", "If using learning, compute the three-qubit features and apply bounded score offsets.", "Optional corrected scores"],
                ["6", "Choose the action with minimum score and deploy its fitted count rule.", "Wavelength, gate start, width and OOK decisions"],
            ], [14, 100, 60]),
        "notation": (
            "Table 2. Nomenclature for the optical model and selector",
            ["Symbol", "Quantity", "Unit"],
            [
                [r"$\lambda,L,E$", "Wavelength, nominal range and emitted pulse energy", "nm, m, J"],
                [r"$a_\lambda,b_\lambda,\beta_\lambda$", "Absorption, scattering and ambient arrival rate", "1/m, 1/m, counts/ns"],
                [r"$P_\lambda,S_\lambda,h_\lambda$", "Prompt mass, pre-tail-absorption mass and impulse response", "Counts, counts, counts/ns"],
                [r"$\delta_\lambda,\sigma_\lambda,\theta_\ell$", "Prompt offset, prompt width and gamma scale", "ns"],
                [r"$u,s,w,T$", "Hardware action, gate start, width and symbol period", "Index, ns, ns, ns"],
                [r"$H_{u,j},B_u$", "Signal gate mass at lag j and effective baseline", "Expected counts"],
                [r"$M,Y,V_{\lambda,j}$", "Active pixels, firing count and lit trials at risk", "Counts"],
                [r"$p_{u,b,\mathbf z}, f_u$", "Pixel firing probability and marginal count mass", "Dimensionless"],
                [r"$\widehat R_u, q_u, R_u^{\mathrm{d}}$", "Physical score, residual score and true deployment BER", "Dimensionless"],
                [r"$\mathcal G$", "Action regret under common fitted rules", "Dimensionless"],
            ], [46, 81, 47]),
        "regimes": (
            "Table 3. Independent simulation splits and test stresses",
            ["Split or regime", "Links", "Conditions"],
            [
                ["Train / validation", "4,480 / 768", "Ordinary generator with separate seeds. Used for learning and validation choices."],
                ["Ordinary", "576", "Range 8–38 m and 490 nm background scale 0.07–1.95 counts/ns, before tilt and floor."],
                ["High CDOM", "576", "490 nm CDOM absorption 0.063–0.148 per m and range 8–30 m."],
                ["Sediment", "576", "490 nm scattering 0.077–0.19 per m, tail multiplier 0.90–1.75 and range 11–42 m."],
                ["Bright ambient", "576", "Background scale 1.9–8.2 counts/ns with wavelength tilt of either sign."],
                ["Timing shift", "576", "Common timing offset 1.06–2.55 ns, local timing standard deviation 0.36 ns and prompt width 0.37–0.71 ns."],
                ["Second return", "576", "Second mode receives 24–62% of the initial scattered mass. Extra onset 2.75–8.4 ns."],
            ], [40, 26, 108]),
        "ber": (
            "Table 4. Mean simulated uncoded BER by test regime (%)",
            ["Selector", "Ordinary", "High CDOM", "Sediment", "Bright ambient", "Timing shift", "Second return"],
            ber, [56, 19, 19, 20, 20, 20, 20]),
        "contrasts": (
            "Table 5. Paired BER differences by test regime (percentage points)",
            ["Regime", "Physics − energy-first", "Physics − raw", "Hybrid − physics", "Hybrid − dense"],
            paired, [27, 36.75, 36.75, 36.75, 36.75]),
    }

def cite(s, order):
    def replace(match):
        keys = [part.strip().removeprefix("@") for part in match[1].split(",")]
        numbers = []
        for key in keys:
            if key not in META:
                raise ValueError(f"Unknown citation key {key}")
            numbers.append(order.setdefault(key, len(order) + 1))
        return ", ".join(f"[{number}]" for number in sorted(set(numbers)))
    return re.sub(r"\[(@[a-z0-9_]+(?:\s*,\s*@[a-z0-9_]+)*)\]", replace, s)


def reference(key, number):
    ref = META[key]
    volume, separator, locator = ref["pages"].partition(", ")
    if not separator:
        locator, volume = volume, ""
    names = ref["authors"].split(", ")
    if len(names) > 6:
        authors = names[0] + " et al."
    elif len(names) > 1:
        authors = ", ".join(names[:-1]) + (", and " if len(names) > 2 else " and ") + names[-1]
    else:
        authors = names[0]
    what = "in Proc. " if ref["type"] == "proceedings-article" else ""
    publication = [f"{what}*{ref['venue']}*"]
    if volume:
        publication.append(f"vol. {volume}")
    if ref["issue"]:
        publication.append(f"no. {ref['issue']}")
    is_article = ref["article_number"] or key in {
        "hybridled", "rgb", "realrate", "mimo", "iout", "tcpa", "photonrates", "detectors",
        "timegate", "spadstat", "cnn", "hdml", "cnrr", "ppm", "rxnr", "qregress",
        "qbenchmark", "qanalysis", "qfourier",
    }
    if is_article:
        publication.append(f"Art. no. {ref['article_number'] or locator}")
    elif locator:
        publication.append(f'{"pp." if "–" in locator or "-" in locator else "p."} {locator}')
    publication.append(str(ref["year"]))
    if key == "camerargb":
        publication.append("early access")
    return f'[{number}] {authors}, “{ref["title"]},” {", ".join(publication)}, doi: [{ref["doi"]}]({ref["url"]}).'


def expand(tables):
    tailnotes = {
        "regimes": "All test links are generated with disjoint seeds. Perturbations use the ordinary settings for quantities not listed here.",
        "ber": "Learned entries average three initialisations. Both oracles use true channel distributions.",
        "contrasts": "Brackets give 95% paired link-bootstrap intervals. A negative value favours the first method in the column heading.",
    }
    source = (ROOT / "manuscript.md").read_text()
    blocks = []
    seen = []
    order = {}
    equation_lengths = []
    for block in source.strip().split("\n\n"):
        table = re.fullmatch(r"\{\{table:([a-z]+)\}\}", block)
        figure = re.fullmatch(r"\{\{figure:(\d+)\}\}", block)
        if table:
            key = table[1]
            seen.append(key)
            caption, headings, rows, widths = tables[key]
            if caption:
                blocks.append(f"**{caption}**")
            pipe = lambda row: "| " + " | ".join(row) + " |"
            blocks.append(cite("\n".join([pipe(headings), pipe(["---"] * len(headings))] +
                                        [pipe(row) for row in rows]), order))
            if key in tailnotes:
                blocks.append(tailnotes[key])
        elif figure:
            num = int(figure[1])
            blocks += [f"![](figures/figure_{num:02d}.png){{width=174mm}}",
                       f"**Fig. {num}.** {CAPTIONS[num-1]}"]
        elif block.startswith("$$\n") and block.endswith("\n$$"):
            body = block[3:-3]
            multiline = re.fullmatch(r"\\begin\{aligned\}\s*(.*?)\s*\\end\{aligned\}", body, re.S)
            parts = [body] if multiline is None else [
                row.replace("&","").strip()
                for row in re.split(r"\\\\[ \t]*\n", multiline[1])
            ]
            equation_lengths.append(len(parts))
            blocks += [f"$$\n{part}\n$$" for part in parts]
        elif block != "{{references}}":
            blocks.append(cite(block, order))
    assert len(CAPTIONS) == 8
    assert set(order) == set(META), set(META) - set(order)
    assert list(tables) == seen, (list(tables), seen)
    assert len(set(record["doi"].lower() for record in META.values())) == len(META)
    refs = [reference(key, number) for key, number in order.items()]
    plain_refs = re.sub(r"\[([^\]]+)\]\((https://doi\.org/[^)]+)\)", r"\2", "\n\n".join(refs))
    (ROOT / "refs" / "references_numbered.txt").write_text(plain_refs + "\n")
    with (ROOT / "refs" / "evidence_matrix.csv").open("w", newline="") as stream:
        fieldnames = ["citation", *next(iter(META.values())).keys()]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(dict(citation=number, **META[key]) for key, number in order.items())
    (QA / "expanded.md").write_text("\n\n".join(blocks + refs) + "\n")
    return order, equation_lengths


def table_style(table, widths):
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for col, width in zip(table.columns, widths):
        col.width = Mm(width)
    properties = table._tbl.tblPr
    for existing in list(properties.findall(qn("w:tblBorders"))):
        properties.remove(existing)
    borders = OxmlElement("w:tblBorders")
    margins = OxmlElement("w:tblCellMar")
    for side in ["top", "bottom", "left", "right", "insideH", "insideV"]:
        border = OxmlElement("w:" + side)
        border.set(qn("w:val"), "single" if side in ("top", "bottom") else "nil")
        border.set(qn("w:color"), "355169")
        border.set(qn("w:sz"), "6")
        borders.append(border)
        if side in ("top", "bottom", "left", "right"):
            margin = OxmlElement("w:" + side)
            margin.set(qn("w:w"), "65")
            margin.set(qn("w:type"), "dxa")
            margins.append(margin)
    properties.append(borders)
    properties.append(margins)
    rows = table.rows
    for i, row in enumerate(rows):
        no_split(row)
        if i == 0:
            row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for j, cell in enumerate(row.cells):
            cell.width = Mm(widths[j])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cp = cell._tc.get_or_add_tcPr()
            shade = OxmlElement("w:shd")
            shade.set(qn("w:fill"), "FFFFFF")
            cp.append(shade)
            if i == 0:
                bb = OxmlElement("w:tcBorders")
                b = OxmlElement("w:bottom")
                b.set(qn("w:val"), "single")
                b.set(qn("w:sz"), "4")
                b.set(qn("w:color"), "55728C")
                bb.append(b)
                cp.append(bb)
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_before = Pt(1.7)
                paragraph.paragraph_format.space_after = Pt(1.7)
                paragraph.paragraph_format.line_spacing = 1.02
                paragraph.paragraph_format.keep_with_next = i < len(rows) - 1
                paragraph.alignment = (WD_ALIGN_PARAGRAPH.LEFT if j == 0 or widths[j] >= 40
                                       else WD_ALIGN_PARAGRAPH.CENTER)
                for run in paragraph.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(10)
                    run.font.bold = i == 0
                    run.font.color.rgb = RGBColor(0, 0, 0)


def math_fix(document):
    for element in document.element.findall(".//" + qn("m:r")):
        props = element.find(qn("w:rPr"))
        mprops = element.find(qn("m:rPr"))
        if props is None:
            props = OxmlElement("w:rPr")
            element.insert(1 if mprops is not None else 0, props)
        fonts = OxmlElement("w:rFonts")
        fonts.set(qn("w:ascii"), "Latin Modern Math")
        fonts.set(qn("w:hAnsi"), "Latin Modern Math")
        props.append(fonts)
        if mprops is not None:
            style = mprops.find(qn("m:sty"))
            if (style is not None and style.get(qn("m:val")) == "p"
                    and mprops.find(qn("m:scr")) is None and mprops.find(qn("m:nor")) is None):
                mprops.append(OxmlElement("m:nor"))
    order = {"begChr": 0, "sepChr": 1, "endChr": 2, "grow": 3, "shp": 4, "ctrlPr": 5}
    for props in document.element.findall(".//" + qn("m:dPr")):
        for child in sorted(list(props), key=lambda el: order.get(el.tag.split("}")[-1], 10)):
            props.append(child)


def build():
    OUT.mkdir(exist_ok=True)
    QA.mkdir(exist_ok=True)
    tables = make_tables()
    order, equation_lengths = expand(tables)
    subprocess.run([
        "pandoc", "-f", "markdown+tex_math_dollars", "--resource-path", str(ROOT),
        str(QA / "expanded.md"), "-o", str(QA / "pandoc.docx"),
    ], check=True, cwd=ROOT)
    document = Document(QA / "pandoc.docx")
    style_doc(document)
    document.styles["Caption"].font.italic = False
    for table, (_, _, _, widths) in zip(document.tables, tables.values(), strict=True):
        table_style(table, widths)
    all_display = [
        (paragraph, paragraph._p.find(".//" + qn("m:oMathPara")).find(qn("m:oMath")))
        for paragraph in document.paragraphs
        if paragraph._p.find(".//" + qn("m:oMathPara")) is not None
    ]
    assert len(all_display) == sum(equation_lengths), (len(all_display),equation_lengths)
    start = 0
    for number, length in enumerate(equation_lengths,1):
        group = all_display[start:start+length]
        equation_table(document,group[0][0],[el for _,el in group],number)
        for paragraph,_ in group[1:]:
            paragraph._p.getparent().remove(paragraph._p)
        start += length
    for paragraph in document.paragraphs:
        plain = paragraph.text
        fmt = paragraph.paragraph_format
        if plain == TITLE:
            paragraph.style = document.styles["Title"]
        elif plain.startswith("[Author names"):
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            fmt.space_after = Pt(11)
        elif paragraph._p.findall(".//" + qn("w:drawing")):
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            fmt.keep_with_next = True
            fmt.space_before = Pt(5)
            fmt.space_after = Pt(2)
        elif re.match(r"^(?:Table|Fig\.) \d+\.", plain):
            paragraph.style = document.styles["Caption"]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            fmt.keep_with_next = plain.startswith("Table ")
            fmt.keep_together = True
        elif plain.startswith(("All test links", "Learned entries average", "Brackets give")):
            paragraph.style = document.styles["Caption"]
            fmt.keep_together = True
        elif re.match(r"^\[\d+\] ", plain):
            fmt.left_indent = Mm(8)
            fmt.first_line_indent = Mm(-8)
            fmt.space_after = Pt(1.6)
            fmt.line_spacing = 1.00
            fmt.keep_together = True
            for run in paragraph.runs:
                run.font.size = Pt(10)
            for run in paragraph._p.findall(".//" + qn("w:hyperlink") + "/" + qn("w:r")):
                pr = run.find(qn("w:rPr"))
                if pr is not None:
                    sz = OxmlElement("w:sz")
                    sz.set(qn("w:val"), "20")
                    pr.append(sz)
        elif plain.startswith("Algorithm 1."):
            fmt.keep_with_next = True
        elif paragraph.style.name.startswith("Heading"):
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        else:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    assert number == 22, number
    assert len(document.inline_shapes) == 8, len(document.inline_shapes)
    for i, shape in enumerate(document.inline_shapes):
        shape._inline.docPr.set("descr", CAPTIONS[i])
    math_fix(document)
    document.core_properties.comments = ""
    document.core_properties.subject = "Joint spectral and temporal gating in photon-counting underwater optical links"
    document.save(OUT / f"{BASENAME}.docx")
    QA.joinpath("document_structure.json").write_text(json.dumps({
        "equations": number, "numbered_tables": len(tables)-1, "algorithms": 1,
        "figures": len(document.inline_shapes), "references": len(order),
        "peer_reviewed_2024_onward": sum(r["year"] >= 2024 and r["type"]=="journal-article" for r in META.values()),
    }, indent=2))
    return document


if __name__ == "__main__":
    build()
