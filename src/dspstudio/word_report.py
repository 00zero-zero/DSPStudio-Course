"""将同一份中文实验记录导出为可编辑 Word 文档。"""
from pathlib import Path
import re

def export_word(root):
    from docx import Document
    from docx.shared import Cm, Pt
    from docx.oxml.ns import qn
    root=Path(root)
    doc=Document()
    section=doc.sections[0]
    section.page_width=Cm(21);section.page_height=Cm(29.7)
    section.top_margin=Cm(3);section.bottom_margin=Cm(2.5)
    section.left_margin=section.right_margin=Cm(2.5)
    section.gutter=Cm(1)
    for style in ("Normal","Title","Heading 1","Heading 2"):
        fmt=doc.styles[style]
        fmt.font.name="宋体" if style=="Normal" else "黑体"
        fmt._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"),fmt.font.name)
        fmt.font.size=Pt(12 if style=="Normal" else 16 if style=="Title" else 14 if style=="Heading 1" else 12)
        fmt.paragraph_format.space_after=Pt(6)
    doc.styles["Normal"].paragraph_format.line_spacing=Pt(20)
    lines=(root/"report.md").read_text(encoding="utf8").splitlines()
    i=0
    while i<len(lines):
        line=lines[i].strip();i+=1
        if not line:continue
        if line.startswith("|"):
            rows=[line]
            while i<len(lines) and lines[i].startswith("|"):
                rows.append(lines[i]);i+=1
            cells=[[v.strip() for v in row.strip("|").split("|")] for row in rows
                   if not all(re.fullmatch(r"[: -]+",v) for v in row.strip("|").split("|"))]
            if not cells:continue
            table=doc.add_table(rows=0,cols=len(cells[0]));table.style="Table Grid"
            for row in cells:
                for cell,value in zip(table.add_row().cells,row):cell.text=value
        elif line.startswith("!["):
            m=re.fullmatch(r"!\[(.*?)\]\((.*?)\)",line)
            if m:
                path=root/m.group(2)
                if path.is_file():
                    doc.add_picture(str(path),width=Cm(14.5))
                    caption=doc.add_paragraph(m.group(1));caption.alignment=1
        elif line.startswith("# "):doc.add_heading(line[2:],0)
        elif line.startswith("## "):doc.add_heading(line[3:],1)
        elif line.startswith("### "):doc.add_heading(line[4:],2)
        else:doc.add_paragraph(line)
    path=root/"report.docx";doc.save(path)
    return path
