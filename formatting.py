"""Single-column Word typography and native equation helpers."""
import copy,re
from docx.shared import Mm,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
TITLE = 'Joint Wavelength and Detection-Gate Selection for Blue–Green Underwater Optical Communication With Hybrid Quantum–Classical Deep Learning'
def no_split(row):row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))

def font_style(st,name,size,bold=None):
    st.font.name=name;st.font.size=Pt(size);st.font.color.rgb=RGBColor(0,0,0)
    if bold is not None:st.font.bold=bold
    rp=st.element.get_or_add_rPr();fonts=rp.find(qn('w:rFonts'))
    if fonts is None:fonts=OxmlElement('w:rFonts');rp.insert(0,fonts)
    for a in list(fonts.attrib):
        if 'theme' in a.lower():del fonts.attrib[a]
    for a in ['ascii','hAnsi','eastAsia','cs']:fonts.set(qn('w:'+a),name)
    for b in st.element.findall('.//'+qn('w:pBdr')):b.getparent().remove(b)

def style_doc(d):
    # Normalize Pandoc's style names to the Word names used by python-docx.
    for st in d.styles:
        if re.fullmatch(r'Heading[1-9]',st.style_id):st.element.find(qn('w:name')).set(qn('w:val'),'heading '+st.style_id[-1])
    sec=d.sections[0];sec.page_width=Mm(210);sec.page_height=Mm(297);sec.top_margin=Mm(19);sec.left_margin=sec.right_margin=Mm(18);sec.bottom_margin=Mm(19);sec.footer_distance=Mm(7)
    for st in d.styles:
        if st.type in [1,2]:font_style(st,'Times New Roman',12)
    for name,size in [('Title',16),('Heading 1',14),('Heading 2',14),('Heading 3',14)]:
        s=d.styles[name];font_style(s,'Times New Roman',size,True);s.paragraph_format.space_before=Pt(8 if name!='Title' else 0);s.paragraph_format.space_after=Pt(3);s.paragraph_format.keep_with_next=True
    d.styles['Title'].paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER
    for name in ['Normal','Body Text','First Paragraph']:
        if name in d.styles:
            s=d.styles[name];s.paragraph_format.line_spacing=1.10;s.paragraph_format.space_after=Pt(4);s.paragraph_format.first_line_indent=Mm(0);s.paragraph_format.widow_control=True
    for name in ['Caption','Image Caption','Table Caption']:
        if name in d.styles:
            font_style(d.styles[name],'Times New Roman',10,False);d.styles[name].paragraph_format.space_after=Pt(3);d.styles[name].paragraph_format.space_before=Pt(3)
    foot=sec.footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.CENTER;fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');foot._p.append(fld)
    for name in ['Footer','Header']:
        if name in d.styles:font_style(d.styles[name],'Times New Roman',10,False)
    for shape in d.inline_shapes:shape.width=Mm(174);shape.height=Mm(174*101/175)
    d.core_properties.author='';d.core_properties.last_modified_by='';d.core_properties.title=TITLE

def equation_table(d,p,math,num):
    previous=p._p.getprevious()
    if previous is not None and previous.tag==qn('w:p'):
        previous.get_or_add_pPr().append(OxmlElement('w:keepNext'))
    t=d.add_table(rows=1,cols=2);t.autofit=False;t.alignment=WD_TABLE_ALIGNMENT.CENTER
    for col,w in zip(t.columns,[160,14]):col.width=Mm(w)
    for c,w in zip(t.rows[0].cells,[160,14]):c.width=Mm(w);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
    left=t.cell(0,0)
    for i,element in enumerate(math):
        eq=left.paragraphs[0] if i==0 else left.add_paragraph()
        eq.alignment=WD_ALIGN_PARAGRAPH.CENTER
        eq._p.append(copy.deepcopy(element))
        eq.paragraph_format.space_before=Pt(4 if i==0 else 1)
        eq.paragraph_format.space_after=Pt(4 if i==len(math)-1 else 1)
        eq.paragraph_format.line_spacing=1.0
    np=t.cell(0,1).paragraphs[0]
    np.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    np.add_run('('+str(num)+')')
    np.paragraph_format.space_after=Pt(0)
    np.paragraph_format.space_before=Pt(0)
    borders=OxmlElement('w:tblBorders')
    for side in ['top','bottom','left','right','insideH','insideV']:
        b=OxmlElement('w:'+side);b.set(qn('w:val'),'nil');borders.append(b)
    t._tbl.tblPr.append(borders);no_split(t.rows[0]);p._p.addprevious(t._tbl);p._p.getparent().remove(p._p)
