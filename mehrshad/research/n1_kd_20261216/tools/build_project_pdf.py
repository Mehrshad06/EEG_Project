"""Persian project report with line-wise shaping, embedded Tahoma and audited tables.
Run with bundled Python (ReportLab) and optional local arabic-reshaper/python-bidi.
"""
from pathlib import Path
import os,sys,json,re,html,math
DEPS=Path(__file__).resolve().parents[1]/'pdf_rtl_deps'
if DEPS.exists():sys.path.insert(0,str(DEPS))
import arabic_reshaper
from bidi.algorithm import get_display
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import BaseDocTemplate,PageTemplate,Frame,Flowable,Spacer,PageBreak,NextPageTemplate,LongTable,TableStyle,Image,KeepTogether
from reportlab.lib.pagesizes import A4,landscape
from reportlab.lib import colors
from PIL import Image as PILImage
O=Path(__file__).resolve().parents[1]/'reports'
FONT=Path('C:/Windows/Fonts');pdfmetrics.registerFont(TTFont('Persian',str(FONT/'tahoma.ttf')));pdfmetrics.registerFont(TTFont('PersianBold',str(FONT/'tahomabd.ttf')))
INK=colors.HexColor('#20374B');ACCENT=colors.HexColor('#287F8A');LIGHT=colors.HexColor('#EAF1F5')
def clean(t):
    t=re.sub(r'!\[([^\]]*)\]\([^)]*\)',r'\1',t);t=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',r'\1 (\2)',t);return html.unescape(t.replace('**','').replace('`','').replace('–','-').replace('—','-').replace('‑','-'))
def has_arabic(t):return bool(re.search('[\u0600-\u06ff]',t))
def visual(t):return get_display(arabic_reshaper.reshape(t),base_dir='R' if has_arabic(t) else 'L')
class Text(Flowable):
    def __init__(self,text='',size=10.0,bold=False,color=INK,align=None,lines=None):
        super().__init__();self.text=clean(text);self.size=size;self.font='PersianBold' if bold else 'Persian';self.leading=size*1.58;self.color=color;self.align=align;self.fixed=lines;self.spaceAfter=size*.45
    def wrap(self,width,height):
        self.width=width;self.lines=[]
        if self.fixed is not None:self.lines=self.fixed
        else:
            for paragraph in self.text.split('\n'):
                line=''
                for word in paragraph.split():
                    candidate=(line+' '+word).strip()
                    if pdfmetrics.stringWidth(visual(candidate),self.font,self.size)<=width:
                        line=candidate;continue
                    if line:self.lines.append(line);line=''
                    if pdfmetrics.stringWidth(visual(word),self.font,self.size)>width:
                        fragment=''
                        for char in word:
                            if fragment and pdfmetrics.stringWidth(visual(fragment+char),self.font,self.size)>width:self.lines.append(fragment);fragment=''
                            fragment+=char
                        line=fragment
                    else:line=word
                if line:self.lines.append(line)
        self.height=max(1,len(self.lines))*self.leading;return width,self.height
    def split(self,width,height):
        self.wrap(width,height);n=int(height//self.leading)
        if n<2:return []
        if n>=len(self.lines):return [self]
        return [Text(size=self.size,bold=self.font.endswith('Bold'),color=self.color,align=self.align,lines=self.lines[:n]),Text(size=self.size,bold=self.font.endswith('Bold'),color=self.color,align=self.align,lines=self.lines[n:])]
    def draw(self):
        c=self.canv;c.setFont(self.font,self.size);c.setFillColor(self.color)
        for i,line in enumerate(self.lines):
            y=self.height-(i+1)*self.leading+self.size*.25;v=visual(line)
            if self.align=='center':c.drawCentredString(self.width/2,y,v)
            elif self.align=='left' or (self.align is None and not has_arabic(line)):c.drawString(0,y,v)
            else:c.drawRightString(self.width,y,v)

W,H=A4;M=38;CONTENT=W-2*M
def tbl(headers,rows,width=CONTENT,land=False):
    n=len(headers);rtl=has_arabic(headers[0]);base=[width*.35]+[width*.65/(n-1)]*(n-1) if n>1 else [width]
    if headers[0]=='Norm':base=[36,132]+[(width-168)/(n-2)]*(n-2)
    if land:base=[205]+[(width-205)/(n-1)]*(n-1)
    if rtl:headers=headers[::-1];rows=[r[::-1] for r in rows];base=base[::-1]
    data=[[Text(str(x),size=8.1 if not land else 7.1,bold=True,align='center') for x in headers]]
    data += [[Text(str(x),size=8 if not land else 6.9,align='center' if j else None) for j,x in enumerate(row)] for row in rows]
    t=LongTable(data,colWidths=base,repeatRows=1,hAlign='CENTER');t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),LIGHT),('LINEBELOW',(0,0),(-1,0),.7,ACCENT),('LINEBELOW',(0,1),(-1,-1),.2,colors.HexColor('#D7DFE6')),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]));return t
def fig(path,width=CONTENT,maxheight=510):
    image=PILImage.open(path);w,h=image.size;ratio=min(width/w,maxheight/h);return Image(str(path),width=w*ratio,height=h*ratio)
def markdown(text,story):
    lines=text.splitlines();i=0
    while i<len(lines):
        s=lines[i].strip()
        if not s:i+=1;continue
        if s.startswith('|'):
            table=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                row=[c.strip() for c in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch('[-: ]+',c) for c in row):table.append(row)
                i+=1
            if table:story.extend([tbl(table[0],table[1:]),Spacer(1,10)])
            continue
        image=re.match(r'!\[[^]]*\]\(([^)]+)\)',s)
        if image:
            path=O/image.group(1)
            if path.exists():story.extend([fig(path),Spacer(1,10)])
            i+=1;continue
        if s.startswith('#'):
            level=len(s)-len(s.lstrip('#'));story.append(Text(s.lstrip('#').strip(),size=16 if level==1 else 12.4 if level==2 else 11.1,bold=True,color=ACCENT));i+=1;continue
        paragraph=[s];i+=1
        while i<len(lines) and lines[i].strip() and not lines[i].strip().startswith(('#','|','![')):
            paragraph.append(lines[i].strip());i+=1
        story.append(Text(' '.join(paragraph)))

def onpage(canvas,doc):
    w,h=canvas._pagesize;canvas.setStrokeColor(ACCENT);canvas.setLineWidth(.6);canvas.line(M,h-28,w-M,h-28);canvas.setFillColor(INK);canvas.setFont('Persian',8);canvas.drawRightString(w-M,h-21,visual('پروژه EEG | گزارش پژوهش و کنترل کیفیت'));canvas.setFont('Helvetica',8);canvas.drawString(M,21,'EEG Project | 2026-12-16');canvas.drawRightString(w-M,21,str(doc.page))
def main():
    payload=json.loads((O/'report_payload.json').read_text(encoding='utf-8'));path=O/'EEG_Project_Complete_Review_20261216_FA.pdf';doc=BaseDocTemplate(str(path),pagesize=A4,title='گزارش جامع پروژه EEG و بررسی N1',author='EEG Project Research',leftMargin=M,rightMargin=M,topMargin=42,bottomMargin=38)
    lw,lh=landscape(A4);doc.addPageTemplates([PageTemplate(id='portrait',frames=[Frame(M,38,W-2*M,H-80,id='p',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)],onPage=onpage,pagesize=A4),PageTemplate(id='landscape',frames=[Frame(M,38,lw-2*M,lh-80,id='l',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)],onPage=onpage,pagesize=landscape(A4))])
    story=[Spacer(1,35),Text('مرحله‌بندی خواب با EEG',size=27,bold=True,color=INK),Text('گزارش جامع کار، مرور N1 و مسیر انتقال به EEG داخل‌گوش',size=17,bold=True,color=ACCENT),Spacer(1,18),Text('۱۶ دسامبر ۲۰۲۶ | نسخهٔ قابل بررسی و بازتولید',size=11),Spacer(1,18)]
    story.append(Text('این گزارش نتایج قبلی پروژه، بررسی سه فایل جدید تیم، اصلاح روش ارزیابی teacher/student، ده اجرای کنترل‌شدهٔ جدید، تکمیل تحلیل ویژگی‌ها و ورود اولین شب واقعی داخل‌گوش را کنار هم ثبت می‌کند. اعداد مقاله، خروجی نوت‌بوک دوستان و نتایج اجرای خودمان با هم ادغام نشده‌اند.'))
    story.append(tbl(['بخش','دامنه'],[['مقایسهٔ قبلی','۶۶ ردیف؛ ۲۰ فرد و ۴۶٬۲۱۱ اپک؛ holdout بازاستفاده‌شده'],['پایلوت اصلاح‌شده','دو teacher و هشت student؛ ۱۲train/۴val/۴test؛ سقف ۱۲epoch'],['ورود داخل‌گوش','EESM19 و EESM23؛ inventory صد شب PSG؛ یک شب پایلوت'],['تحلیل مکمل ویژگی','زمانی‌تنها، فرکانسی‌تنها، ترکیب و اهمیت ۵۵ ویژگی؛ فقط validation']]))
    story.append(Spacer(1,15));story.append(Text('جمع‌بندی شواهد: خطای انتخاب مدل روی فرد گزارش نهایی اصلاح شد، اما برتری همیشگی KD، GroupNorm یا loss افزوده تأیید نشد. دادهٔ داخل‌گوش آمادهٔ شروع توسعه است؛ هنوز عملکرد مدل روی جمعیت EESM سنجیده نشده است.'))
    story.append(PageBreak());markdown((O/'REPORT_FA.md').read_text(encoding='utf-8'),story)
    story.append(PageBreak());story.append(Text('مرور دقیق مدارک ارسالی',size=18,bold=True,color=ACCENT))
    audit=(O/'AUDIT_FA.md').read_text(encoding='utf-8');sections=re.split(r'(?m)(?=^## )',audit)
    for sec in sections:
        if sec.startswith(('## بررسی مقاله','## آیا بهترشدن','## ایرادها')):markdown(sec,story)
    story.append(PageBreak());story.append(Text('سوابق پروژه و واکنش آلفا',size=18,bold=True,color=ACCENT))
    story.append(Text('دادهٔ Ostad دارای ۸۴٬۰۲۴ ردیف و شش کانال است. نرخ ۵۰۰هرتز و ترتیب EC/EO/EC/EO در تحلیل اولیه فرض شده و متادیتای مستقل ثبت نشده است. نسبت ذخیره‌شدهٔ آلفای EARL در تشخیص قدیمی حدود ۲٫۶ است؛ نتیجهٔ اکتساب و واکنش آلفاست و برچسب خواب ایجاد نمی‌کند. فایل‌های استاد با SHA256 کنترل شدند و تغییر نکردند.'))
    story.append(Text('Sleep-EDF Expanded محلی شامل ۱۹۷ شب از ۱۰۰ فرد است: SC با ۷۸ فرد/۱۵۳ شب و ST با ۲۲ فرد/۴۴ شب. تحلیل قبلی با Fpz-Cz تک‌کاناله، نرخ ۱۰۰هرتز و اپک ۳۰ثانیه‌ای انجام شد؛ تقسیم ۶۴train/۱۶val/۲۰test در سطح فرد بود. نتیجهٔ انتخاب‌شدهٔ قبلی boundary_gru20 برابر ۸۰٫۴۶٪ دقت، ۷۷٫۰۸٪ macro-F1 و ۵۲٫۲۴٪ N1-F1 بود. اختلاف توصیفی نسبت به مدل قبلی خودمان برای متوسط افراد شامل صفر بود؛ بهبود قطعی جمعیتی اثبات نشده بود.'))
    story.append(Text('تمام ۶۶ ردیف قدیمی در پیوست آمده‌اند. این جدول با پایلوت جدیدِ EDF20 و چهار فرد آزمون، یا با اعداد منتشرشدهٔ مقاله، یک آزمایش مشترک نیست. معیار انتخاب مدل جدید فقط validation بوده است.'))
    for name in ['historical_feature_ablation.png','historical_temporal_comparison.png','historical_example_hypnogram.png']:
        if (O/name).exists():story.extend([fig(O/name,maxheight=400),Spacer(1,12)])
    story.append(PageBreak());story.append(Text('کتابخانهٔ مقالات و منابع',size=18,bold=True,color=ACCENT))
    story.append(Text('فهرست حافظهٔ کم‌توکن Books/READ_FIRST.md و manifest شامل ۲۱ یادداشت بررسی‌شده است. منبع اصلی هر یادداشت با DOI و هش نگه داشته شده؛ بعضی منابع XML/HTML یا نسخهٔ پذیرفته‌شدهٔ نویسندگان هستند. مقالهٔ جدید P21 با ممیزی اختلاف MF1 و MGm ثبت شد.'))
    story.append(tbl(['ID','Paper / note','DOI'],[[r['id'],r['title'].replace('_',' '),r.get('doi','-')] for r in payload['literature']]))
    story.append(PageBreak());story.append(Text('بازتولید، مسیر فایل‌ها و وضعیت تکمیل',size=18,bold=True,color=ACCENT))
    for text in ['مسیر فعلی: C:/0Me/EEG_Project. کدهای جدید مسیر پروژه را از محل فایل خود پیدا می‌کنند؛ مسیرهای مطلق C:/Me در بعضی سوابق قدیمی، اسناد تاریخی‌اند و مبنای اجرای جدید قرار نگرفتند.','نسخهٔ اصلی ورودی‌ها در mehrshad/external_review/team_20261216 و مقاله در Books/papers نگه داشته شده است. sourceهای کد، داده‌های خلاصه و نتایج در mehrshad/research/n1_kd_20261216 قرار دارند.','دادهٔ خام EESM، cacheهای NumPy و checkpointها در رایانه باقی می‌مانند و مطابق قواعد مخزن وارد Git نمی‌شوند. hash وزن‌ها و طرح‌های split برای قابلیت بررسی ثبت شده‌اند.','دستور train_corrected_kd.py برای BN و groupnorm_adapter.py --run edf20_gn_pilot برای GN است. ارزیابی با --evaluate فقط پس از تکمیل وزن‌ها و فریز اجرا شد. اجرای مجدد ارزیابیِ تمام‌شده به نتیجهٔ ذخیره‌شده ارجاع می‌دهد.','طرح nested20fold آماده و کنترل شده است؛ آموزش کامل آن هنوز اجرا نشده. سازندهٔ هدف نرمِ دو نمره‌گذار روی متادیتای توسعه آزموده شده، ولی آموزش با آن هنوز انجام نشده است.','گام بعدیِ موجه: چند فرد دیگر از بخش توسعهٔ EESM، کنترل مستقل هم‌ترازی و montage، سپس teacher با PSG/EOG و student با ear-EEG. یک شب از یک فرد، ارزیابی تعمیم یا آمادگی بالینی را نشان نمی‌دهد.']:
        story.append(Text(text))
    story.append(Text('منابع قابل پیگیری',size=13,bold=True,color=ACCENT))
    for url in ['https://doi.org/10.1109/JBHI.2025.3572886','https://openneuro.org/datasets/ds005185','https://openneuro.org/datasets/ds005178','https://ece.au.dk/en/forskning/forskningscentre/center-for-ear-eeg/datasets','https://physionet.org/content/hmc-sleep-staging/1.1/','https://arxiv.org/abs/1708.02002','https://github.com/Mehrshad06/EEG_Project']:
        story.append(Text(url,size=8.5,align='left'))
    story.extend([NextPageTemplate('landscape'),PageBreak(),Text('پیوست: جدول کامل ۶۶ ردیفیِ آزمایش قبلی',size=17,bold=True,color=ACCENT)])
    story.append(Text('همهٔ اعداد درصدند، به‌جز Kappa. ردیف‌های تکراری raw و اصلاحات برای مقایسهٔ جفت‌شده حفظ شده‌اند؛ همهٔ ردیف‌ها معماری مستقل نیستند. این holdout سابقاً دیده شده است.',size=9))
    old=payload['historical_results'];headers=['Method','Val MF1','ACC','MF1','Kappa','W-F1','N1-F1','N2-F1','N3-F1','REM-F1'];rows=[]
    for r in old:
        values=[]
        for key in ['validation_macro_f1','test_accuracy','test_macro_f1','test_kappa','W_f1','N1_f1','N2_f1','N3_f1','REM_f1']:
            v=r.get(key,'');values.append('-' if not v else f'{float(v):.3f}' if key=='test_kappa' else f'{100*float(v):.2f}')
        rows.append([r['name']]+values)
    story.append(tbl(headers,rows,width=lw-2*M,land=True));story.append(Spacer(1,14));story.append(Text('پیوست: پنج F1 کامل در ده اجرای اصلاح‌شده',size=15,bold=True,color=ACCENT))
    headers=['Method','Val MF1','ACC','MF1','Kappa','W-F1','N1-F1','N2-F1','N3-F1','REM-F1'];rows=[]
    for r in payload['new_results']:
        rows.append([r['normalization']+'/'+r['model']]+[f'{100*r[k]:.2f}' if k!='test_kappa' else f'{r[k]:.3f}' for k in ['validation_macro_f1','test_accuracy','test_macro_f1','test_kappa','test_W_f1','test_N1_f1','test_N2_f1','test_N3_f1','test_REM_f1']])
    story.append(tbl(headers,rows,width=lw-2*M,land=True));doc.build(story);print('PDF BUILT',path,flush=True)
if __name__=='__main__':main()
