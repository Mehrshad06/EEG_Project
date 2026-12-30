# وضعیت Milestone 1

کد LOSO واقعی و ارزیاب فردمحور آماده‌اند. آموزش کامل BF16 در ۱۰ دور تمام شده است؛ گزارش نهایی در reports/eesm23_loso_report_fa.md و complete_10fold=true در eesm23_loso_complete_analysis.json ثبت شده است. گزارش‌های غربالگری قبلی همراه CSVهای تو‌در‌تو در Git ثبت شده‌اند.

## اجرا

از ریشهٔ مخزن و با Python دارای PyTorch CUDA پروژه اجرا شود. هنگام استفادهٔ GPU توسط پروژهٔ دیگر، اجرای طولانی را شروع نکنید.

```powershell
python -B mehrshad/research/full_training_20261218/test_subject_protocol.py
python -B mehrshad/research/full_training_20261218/run_eesm23_loso.py --plan-only --precision bf16 --out-dir mehrshad/research/full_training_20261218/runs/eesm23_loso_bf16
python -B mehrshad/research/full_training_20261218/run_eesm23_loso.py --smoke-test --precision bf16
python -B mehrshad/research/full_training_20261218/run_eesm23_loso.py --folds all --epochs 40 --patience 8 --batch 4 --precision bf16 --out-dir mehrshad/research/full_training_20261218/runs/eesm23_loso_bf16
python -B mehrshad/research/full_training_20261218/report_eesm23_loso.py --runs mehrshad/research/full_training_20261218/runs/eesm23_loso_bf16
```

برای ادامهٔ benchmark قبلی Sleep-EDF، دستور مستقل زیر همان پروتکل قفل‌شده را استفاده می‌کند. آن را هم‌زمان با آموزش EESM اجرا نکنید.

```powershell
python -B mehrshad/research/full_training_20261218/run_nested20.py --epochs 40 --patience 8 --batch 4
```

## آنچه تست شده

- طرح ۱۰fold با ۷ فرد آموزش، دو فرد validation و یک فرد آزمون. هر فرد دقیقاً یک بار آزمون و دو بار validation است. ۱۹ شب و ۱۲٬۲۲۶ اپک پوشش داده می‌شوند. شب ناقص sub-006/ses-002 با بررسی SHA256 نسخهٔ خراب حذف می‌ماند.
- smoke test با مدل‌های واقعی GroupNorm، یک epoch محدود به دو مینی‌بچ برای هر سه arm عمیق، فقط در fold صفر. هدف بررسی اتصال اجزا و زیان و گرادیان متناهی است. اعداد دقت smoke برای پژوهش قابل استفاده نیستند.
- Teacher از scalp و EOG استفاده می‌کند. Student فقط RT−LT را می‌بیند. آزمون جایگزینی کانال‌های غیرمجاز با NaN و آزمون padding پاس شده‌اند.
- هر سه refinement با بذرهای ۴۳۳، ۴۳۴ و ۴۳۵ و مدل خام KD، temperature scaling، threshold انتخاب‌شده از validation و ارزیاب bootstrap ۱۰۰۰۰ نمونه‌ای در smoke اجرا شدند. پوشهٔ موقت اجرای موفق پاک می‌شود.
- شش آزمون خودکار برای split، متریک، کالیبراسیون، رد اشتراک افراد، threshold و bootstrap پاس شدند. همچنین ۹ پیش‌بینی اعتبارسنجی قبلی بدون تغییر ورودی با ارزیاب جدید بررسی شدند.

## طراحی و ادامه پس از توقف

اصلاح پایداری ۲۰۲۶/۱۲/۳۰: اجرای FP16 اولیه در epoch ۳۶ نخستین Teacher با گرادیان غیرمتناهی متوقف شد. خروجی ناقص در `runs/eesm23_loso` باقی است و با اجرای جدید ترکیب نمی‌شود. اجرای اصلی اصلاح‌شده از ابتدا در مسیر جداگانهٔ `runs/eesm23_loso_bf16` با BF16 بدون loss scaling اجرا می‌شود؛ RTX 4070 پشتیبانی سخت‌افزاری آن را دارد و smoke واقعی سه مدل پاس شده است. واردکردن feature loader قدیمی دیگر تنظیم مشاهده‌پذیری CUDA این runner را تغییر نمی‌دهد. برای GPU فاقد BF16، گزینهٔ `--precision fp32` فقط در مسیر خروجی جدید قابل استفاده است.

پیاده‌سازی در `eesm_loso_engine.py` و رابط CLI در `run_eesm23_loso.py` است. پروتکل و هش داده‌ها و کد در `runs/eesm23_loso/protocol.json` و نسخهٔ قابل ثبت در `protocols/eesm23_loso_protocol.json` قرار دارد. drift هنگام ادامه باعث توقف می‌شود. قفل انحصاری مسیر خروجی از اجرای هم‌زمان دو launcher جلوگیری می‌کند.

Teacher و Studentها همان معماری GroupNorm قبلی را بدون تغییر پنج فایل قفل‌شده استفاده می‌کنند. AdamW با lr=1e-4، weight decay=0.01، cosine schedule، BF16 بدون loss scaling (FP16 تشخیصی با مقیاس اولیهٔ ۱۲۸)، clipping=5، sequence=20 و انتخاب best فقط با validation Macro-F1 به کار می‌رود. last.pt مدل، optimizer، scheduler، scaler و RNGها را اتمی ذخیره می‌کند. خروجی loss غیرمتناهی یا گرادیان غیرمتناهی صریحاً خطا می‌دهد. تغییر hyperparameter هنگام ادامه به مسیر خروجی جدید نیاز دارد.

در مرحلهٔ دوم embedding پس از BiGRU مدل KD ثابت می‌ماند. چهار arm ارزیابی می‌شوند. kd_raw خروجی اصلی است و kd_control، kd_alpha_direct با ستون‌های صفر تا شش و kd_full_dynamic با هر یازده ویژگی، لایهٔ اصلاحی کوچک دارند. StandardScaler فقط با train برازش می‌شود. آموزش سرها هشت epoch روی CPU است. هیچ transition loss یا N1 specialist در این مرحله وجود ندارد.

## ارزیابی و محدودیت‌ها

`eval_subject_protocol.py` رابط عمومی `subject_evaluation.py` است. AP، پنج‌مرحله‌ای Macro-F1، معیارهای N1، خطاهای جفتی با count و rate، NLL، Brier چندکلاسه به‌صورت مجموع مربع خطای کلاس‌ها و ECE با ۱۵ bin را محاسبه می‌کند. metricهای بدون support با مقدار صفر و پرچم defined گزارش می‌شوند. این قرارداد از NaN خام جلوگیری می‌کند و نباید با عملکرد واقعی صفر در حضور support اشتباه شود.

کالیبراسیون و انتخاب آستانه فقط روی دو فرد validation هر fold انجام می‌شود. پیش‌فرض matched-recall همان recall تصمیم argmax مدل KD خام روی validation است. این مقدار برای مقایسهٔ refinementها مشترک است. آستانهٔ انتخاب‌شده و T همراه نام افراد fit ثبت می‌شوند. اشتراک افراد کالیبراسیون و test رد می‌شود.

در گزارش کامل report_eesm23_loso.py هر بذر در CSV جدا حفظ می‌شود، اما معیارها پیش از استنباط درون هر فرد روی سه بذر میانگین می‌شوند. میانگین، SD، median، IQR و فاصلهٔ ۹۵٪ با ۱۰۰۰۰ bootstrap افراد و اختلاف زوجی نسبت به kd_control ذخیره می‌شود. خروجی اولیهٔ engine نیز با بذرهای جدا و مرجع KD خام برای ردگیری باقی می‌ماند. bootstrap بر پیش‌بینی‌های ثابت شرط دارد و عدم‌قطعیت ناشی از آموزش مجدد و انتخاب ایده را پوشش نمی‌دهد. استفادهٔ قبلی از cohort برای توسعه، با این اجرای CV به اعتبارسنجی خارجی تازه تبدیل نمی‌شود.

مسیر EESM در این milestone آفلاین است. BiGRU آیندهٔ قطعه را می‌بیند و پیش‌پردازش موجود zero-phase است. IAF و ویژگی‌های پویا بین اپک‌ها از آینده استفاده نمی‌کنند، اما کل سامانه برای کاربرد real-time تأیید نشده است. RT−LT به دو گوش نیاز دارد. fallback C3−M2 شب sub-002/ses-001 در manifest باقی می‌ماند.

گزارش audit موجود Sleep-EDF از cross-calibration درون validation استفاده می‌کند و صرفاً تشخیصی است. برای هر فرد، T از افراد دیگر همان validation محاسبه می‌شود، اما checkpoint قبلاً با همان مجموعه انتخاب شده بود. این گزارش نتیجهٔ test مستقل نیست.

گزارش‌های واقعی smoke در `reports/smoke_eesm23_loso/` و audit در `reports/nested_validation_audit.json` هستند. خلاصهٔ نهایی کامل فقط پس از تکمیل هر ده fold با پرچم complete_10fold=true معتبر است. اجرای بخشی از foldها به‌صراحت incomplete گزارش می‌شود.
