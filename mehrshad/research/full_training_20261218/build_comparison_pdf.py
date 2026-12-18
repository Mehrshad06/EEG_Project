"""Render truthful current comparison; running jobs remain explicitly pending."""
from pathlib import Path
import importlib.util,json
ROOT=Path(r'C:\0Me\EEG_Project');WORK=ROOT/'mehrshad/research/full_training_20261218';OUT=WORK/'reports'
def onpage(canvas,doc):
    w,h=canvas._pagesize;canvas.setFont('Helvetica',8);canvas.drawString(38,21,'EEG | 2026-12-18');canvas.drawRightString(w-38,21,str(doc.page))
def main():
    source=ROOT/'mehrshad/research/n1_kd_20261216/tools/build_project_pdf.py';spec=importlib.util.spec_from_file_location('rtl_report',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.O=OUT
    data=json.loads((OUT/'full_results.json').read_text());dest=OUT/'Full_Training_Comparison_FA.pdf';doc=m.BaseDocTemplate(str(dest),pagesize=m.A4,title='EEG full training comparison',author='EEG Project',leftMargin=m.M,rightMargin=m.M,topMargin=42,bottomMargin=38)
    lw,lh=m.landscape(m.A4);doc.addPageTemplates([m.PageTemplate(id='portrait',frames=[m.Frame(m.M,38,m.W-2*m.M,m.H-80,id='p',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)],onPage=onpage,pagesize=m.A4),m.PageTemplate(id='landscape',frames=[m.Frame(m.M,38,lw-2*m.M,lh-80,id='l',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)],onPage=onpage,pagesize=m.landscape(m.A4))])
    story=[m.Text('آموزش کامل ۲۰fold و مدل داخل‌گوش',size=21,bold=True,color=m.ACCENT),m.Text('شروع آزمایش: ۱۸ دسامبر ۲۰۲۶؛ وضعیت لحظهٔ ساخت این فایل در متن زیر ثبت شده است.')]
    m.markdown((OUT/'COMPARISON_FA.md').read_text(encoding='utf-8'),story)
    story.extend([m.NextPageTemplate('landscape'),m.PageBreak(),m.Text('پیوست: جدول کامل پروتکل‌ها؛ مقادیر به درصد',size=16,bold=True,color=m.ACCENT)])
    def pct(x):return '-' if x is None or x=='' else f'{float(x)*100:.2f}'
    table=[]
    for r in data['rows']:
        table.append([r['protocol']+' / '+r['model'],str(r.get('test_subjects','-')),pct(r.get('accuracy')),pct(r.get('macro_f1')),pct(r.get('N1_f1')),'complete' if r.get('macro_f1') not in [None,''] else 'PENDING'])
    story.append(m.tbl(['Protocol / model','Test subjects','ACC%','MF1%','N1-F1%','Status'],table,width=lw-2*m.M,land=True));doc.build(story);print(dest)
if __name__=='__main__':main()
