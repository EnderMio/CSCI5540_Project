"""Render the cross-hardware Markdown report as a paginated PDF."""
from html.parser import HTMLParser
from pathlib import Path
import re
import sys

from markdown import markdown
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                Preformatted, SimpleDocTemplate, Spacer, Table,
                                TableStyle)
from svglib.svglib import svg2rlg

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/CROSS_HARDWARE_SPECULATIVE_DECODING_REPORT.md"
OUTPUT = ROOT / "output/pdf/CROSS_HARDWARE_SPECULATIVE_DECODING_REPORT.pdf"


def font_setup():
    candidates = [Path(r"C:/Windows/Fonts/arial.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]
    bolds = [Path(r"C:/Windows/Fonts/arialbd.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")]
    for normal, bold in zip(candidates, bolds):
        if normal.exists() and bold.exists():
            pdfmetrics.registerFont(TTFont("ReportSans", str(normal)))
            pdfmetrics.registerFont(TTFont("ReportSans-Bold", str(bold)))
            return "ReportSans", "ReportSans-Bold"
    return "Helvetica", "Helvetica-Bold"


FONT, BOLD = font_setup()
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], fontName=BOLD,
                          fontSize=20, leading=25, alignment=TA_LEFT, spaceAfter=10, textColor=colors.HexColor("#17365D")))
for level, size in [("h2", 15), ("h3", 12), ("h4", 10.5)]:
    styles.add(ParagraphStyle(name="Report" + level, parent=styles["Heading2"], fontName=BOLD,
                              fontSize=size, leading=size + 3, spaceBefore=9, spaceAfter=5,
                              textColor=colors.HexColor("#17365D")))
styles.add(ParagraphStyle(name="ReportBody", parent=styles["BodyText"], fontName=FONT,
                          fontSize=8.6, leading=12, spaceAfter=5))
styles.add(ParagraphStyle(name="ReportSmall", parent=styles["BodyText"], fontName=FONT,
                          fontSize=7.1, leading=9, spaceAfter=0))
styles.add(ParagraphStyle(name="ReportCell", parent=styles["BodyText"], fontName=FONT,
                          fontSize=6.7, leading=8.2, spaceAfter=0))
styles.add(ParagraphStyle(name="ReportCellHead", parent=styles["BodyText"], fontName=BOLD,
                          fontSize=6.7, leading=8.2, textColor=colors.white, spaceAfter=0))
styles.add(ParagraphStyle(name="ReportBullet", parent=styles["BodyText"], fontName=FONT,
                          fontSize=8.5, leading=11, leftIndent=12, firstLineIndent=-8, spaceAfter=3))


class Blocks(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks = []
        self.tag_stack = []
        self.current_tag = None
        self.current = []
        self.table = []
        self.tr = None
        self.cell = None
        self.list_depth = 0
        self.pre = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in ("h1", "h2", "h3", "h4", "p", "pre", "blockquote"):
            self.current_tag, self.current = tag, []
            self.pre = tag == "pre"
        elif tag == "img":
            self.blocks.append(("img", attrs.get("src", ""), attrs.get("alt", "")))
        elif tag == "table":
            self.table = []
        elif tag == "tr":
            self.tr = []
        elif tag in ("td", "th"):
            self.cell = (tag, [])
        elif tag in ("ul", "ol"):
            self.list_depth += 1
        elif tag == "li":
            self.current_tag, self.current = "li", []
        elif self.current_tag and tag in ("a", "b", "strong", "i", "em", "code", "br", "sup", "sub"):
            if tag == "br":
                self.current.append("<br/>")
            elif tag == "a":
                href = attrs.get("href", "")
                self.current.append(f'<link href="{href}">')
            elif tag in ("b", "strong"):
                self.current.append("<b>")
            elif tag in ("i", "em"):
                self.current.append("<i>")
            elif tag == "code":
                self.current.append('<font name="Courier">')
            else:
                self.current.append(f"<{tag}>")

    def handle_endtag(self, tag):
        if tag in ("h1", "h2", "h3", "h4", "p", "pre", "blockquote") and self.current_tag == tag:
            self.blocks.append((tag, "".join(self.current)))
            self.current_tag, self.current, self.pre = None, [], False
        elif tag == "li" and self.current_tag == "li":
            self.blocks.append(("li", "".join(self.current)))
            self.current_tag, self.current = None, []
        elif tag in ("td", "th") and self.cell:
            self.tr.append((self.cell[0], "".join(self.cell[1])))
            self.cell = None
        elif tag == "tr" and self.tr is not None:
            self.table.append(self.tr)
            self.tr = None
        elif tag == "table":
            self.blocks.append(("table", self.table))
            self.table = []
        elif tag in ("ul", "ol"):
            self.list_depth = max(0, self.list_depth - 1)
        elif self.current_tag and tag in ("a", "b", "strong", "i", "em", "code", "sup", "sub"):
            self.current.append({"a":"</link>", "b":"</b>", "strong":"</b>", "i":"</i>",
                                 "em":"</i>", "code":"</font>", "sup":"</super>", "sub":"</sub>"}.get(tag, ""))

    def handle_data(self, data):
        if self.cell is not None:
            self.cell[1].append(data)
        elif self.current_tag:
            if self.pre:
                self.current.append(data)
            else:
                self.current.append(data.replace("&", "&amp;").replace("<", "&lt;"))


def render_image(src, alt, available_width):
    path = (SOURCE.parent / src).resolve()
    if not path.exists():
        return Paragraph(f"[Missing figure: {alt}]", styles["ReportSmall"])
    if path.suffix.lower() == ".svg":
        drawing = svg2rlg(str(path))
        if drawing and drawing.width:
            scale = min(available_width / drawing.width, 1.0)
            drawing.width *= scale
            drawing.height *= scale
            drawing.scale(scale, scale)
            return KeepTogether([drawing, Paragraph(alt, styles["ReportSmall"]), Spacer(1, 4)])
    img = Image(str(path), width=available_width, height=available_width * .55, kind="proportional")
    return KeepTogether([img, Paragraph(alt, styles["ReportSmall"]), Spacer(1, 4)])


def page(canvas, doc):
    canvas.saveState()
    canvas.setFont(FONT, 7)
    canvas.setFillColor(colors.HexColor("#667085"))
    canvas.drawString(18 * mm, 12 * mm, "Cross-hardware speculative decoding")
    canvas.drawRightString(A4[0] - 18 * mm, 12 * mm, f"{doc.page}")
    canvas.restoreState()


def main():
    html = markdown(SOURCE.read_text(encoding="utf-8"), extensions=["tables", "fenced_code", "sane_lists"])
    parser = Blocks()
    parser.feed(html)
    story = []
    width = A4[0] - 36 * mm
    for kind, *data in parser.blocks:
        value = data[0]
        if kind == "h1":
            story.append(Paragraph(value, styles["ReportTitle"]))
        elif kind in ("h2", "h3", "h4"):
            story.append(Paragraph(value, styles["Report" + kind]))
        elif kind == "p":
            story.append(Paragraph(value, styles["ReportBody"]))
        elif kind == "blockquote":
            story.append(Paragraph(value, styles["ReportSmall"]))
            story.append(Spacer(1, 4))
        elif kind == "li":
            story.append(Paragraph("• " + value, styles["ReportBullet"]))
        elif kind == "pre":
            story.append(Preformatted(value, styles["Code"]))
            story.append(Spacer(1, 5))
        elif kind == "img":
            story.append(render_image(data[0], data[1], width))
        elif kind == "table":
            rows = []
            for ri, row in enumerate(value):
                rows.append([Paragraph(cell, styles["ReportCellHead"] if ri == 0 else styles["ReportCell"])
                             for _, cell in row])
            if rows:
                ncols = max(len(r) for r in rows)
                col_widths = [width / ncols] * ncols
                tbl = Table(rows, colWidths=col_widths, repeatRows=1, hAlign="LEFT")
                tbl.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#315A7D")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F5F8")]),
                    ("GRID", (0, 0), (-1, -1), .25, colors.HexColor("#D4DCE5")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                    ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]))
                story.extend([tbl, Spacer(1, 7)])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
                            topMargin=16*mm, bottomMargin=19*mm, title=SOURCE.stem,
                            author="KleinBlue C")
    doc.build(story, onFirstPage=page, onLaterPages=page)
    print(OUTPUT)


if __name__ == "__main__":
    main()
