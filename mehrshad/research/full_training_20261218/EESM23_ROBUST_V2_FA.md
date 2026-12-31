# پروتکل EESM23 LOSO V2

مقایسهٔ کنترل‌شدهٔ مجموعهٔ «نرمال‌سازی robust هر شب + clipping» با V1 در `runs/eesm23_loso_bf16` است. این مقایسه سهم مستقل scaling و clipping را جدا نمی‌کند. مقایسه پس از دیدن خروجی V1 طراحی شده و تأیید خارجی تازه نیست.

## تنها مداخلهٔ آموزشی

برای هر کانال هر شب، فقط از نمونه‌های معتبر آماده‌شدهٔ همان شب و بدون خواندن برچسب، median و IQR محاسبه می‌شود. سپس `scale=max(IQR/1.3489795,1e-6)` و `clip((x-median)/scale,-10,10)` اعمال می‌شود. این ورودی هم به مدل و هم به استخراج ویژگی‌های پویای گوش داده می‌شود. هیچ نرمال‌سازی اپک‌به‌اپک وجود ندارد. augmentation قبلی پس از این پردازش بدون تغییر باقی است؛ بنابراین کران ۱۰ مربوط به ورودی قبل از augmentation است.

آمار کل شب test بدون برچسب استفاده می‌شود؛ این adaptation آفلاین است و causal online نیست. IAF و تاریخچهٔ ویژگی‌ها روی همین سیگنال پیش‌پردازش‌شده در ابتدای شب و gap reset می‌شوند. StandardScaler ویژگی‌ها همچنان فقط با train برازش می‌شود.

همان ۱۰ split، ۱۹ شب، ۱۲٬۲۲۶ اپک، GroupNorm، BF16، AdamW، scheduler، augmentation، وزن N1=2، KL با T=3 و cosine=0.5، ۴۰ epoch، patience=8، batch=4 و بذرها حفظ شده‌اند. best مدل عمیق فقط با validation Macro-F1 انتخاب می‌شود. سه سر refinement همان هشت epoch ثابت، CE بدون وزن و بذرهای 433/434/435 دارند. فقط raw/control/direct-alpha/full-dynamic مجازند.

## اجرا

از ریشهٔ مخزن، با Python دارای PyTorch CUDA:

```powershell
python -B mehrshad/research/full_training_20261218/run_eesm23_loso.py --plan-only --precision bf16 --norm robust_night_clip10 --out-dir mehrshad/research/full_training_20261218/runs/eesm23_loso_robust
python -B mehrshad/research/full_training_20261218/run_eesm23_loso.py --smoke-test --precision bf16 --norm robust_night_clip10
python -B -u mehrshad/research/full_training_20261218/run_eesm23_loso.py --folds all --epochs 40 --patience 8 --batch 4 --precision bf16 --norm robust_night_clip10 --out-dir mehrshad/research/full_training_20261218/runs/eesm23_loso_robust *> mehrshad/research/full_training_20261218/eesm23_loso_robust.log
python -B mehrshad/research/full_training_20261218/report_eesm23_robust.py
```

خروجی‌های موقت smoke فقط در `runs/_smoke_eesm23_robust` ایجاد و پس از موفقیت پاک می‌شوند. گزارش smoke و خروجی مقدماتی engine در namespaceهای جدا با پیشوند `eesm23_loso_robust` قرار دارند. اجرای engine روی پوشهٔ V1 صریحاً رد می‌شود. هش و اندازهٔ ۵۳۶ فایل baseline قبل از اجرا ثبت شده و در پایان دوباره بررسی می‌شود؛ فایل‌های baseline نوشته نمی‌شوند.

## ارزیابی ثابت و مکمل جداگانه

ارزیاب اصلی بدون تغییر معیارهای V1، با نام فایل‌های V2 اجرا می‌شود. میانگین سه بذر ابتدا درون هر فرد محاسبه و سپس ۱۰۰۰۰ bootstrap روی همان ۱۰ فرد انجام می‌شود. CI اختلاف‌ها زوجی V2−V1 است. هویت و برچسب تمام اپک‌های test بین دو نسخه تطبیق داده می‌شود.

مکمل Full Dynamic تصمیم جداگانه‌ای دارد: پس از T برازش‌شده فقط روی validation، به logit کلاس N1 مقدار `log(multiplier)` اضافه می‌شود. شبکهٔ ثابت ۸۱ ضریب لگاریتمی در بازهٔ ۰٫۲۵ تا ۴، Macro-F1 با وزن برابر دو فرد validation را بیشینه می‌کند، با قید Precision حداقل `max(0.20, baseline validation precision)`. در تساوی، ضریب نزدیک‌تر به یک انتخاب می‌شود؛ اگر هیچ گزینه‌ای مجاز نباشد، argmax اولیه حفظ می‌شود. این قید روی test تضمین نمی‌شود. نتیجه در جدول مستقل است و argmax یا جدول اصلی را تغییر نمی‌دهد.

آستانه و T، وزن‌ها یا سرها روی test انتخاب نمی‌شوند. بعد از گزارش outer-test نباید hyperparameter همین آزمایش را برای بهبود عدد test تغییر داد.
