# مرور N1، تقطیر دانش و EEG داخل‌گوش — ۲۰۲۶-۱۲-۱۶

گزارش یکپارچه: [PDF](reports/EEG_Project_Complete_Review_20261216_FA.pdf).
مرور جزئی سه فایل تیم: [AUDIT_FA.md](reports/AUDIT_FA.md).
جدول جدید: [۱۰ اجرا](reports/corrected_kd_results.csv). جدول تاریخی: [۶۶ ردیف](reports/historical_66_results.csv).
نوت‌بوک اجراشده و بدون آموزش خودکار: [n1_kd_review.ipynb](notebooks/n1_kd_review.ipynb).

دو teacher و هشت student، split فردمحور ۱۲/۴/۴، سقف ۱۲ epoch، early stopping فقط validation.
انتخاب student پیش از test: GN/student_kd؛ Test MF1=69.37% و N1 F1=43.12%.
KD در BN مفید بود و در GN بهبود نداد. این cohort قبلاً در پروژه استفاده شده؛ نتیجه مستقل خارجی نیست.
برنامهٔ nested20 آماده است ولی آموزش کامل ۲۰fold اجرا نشده. EESM فقط آماده‌سازی داده دارد؛ مدل روی آن آموزش ندیده است.

## فایل‌ها و بازتولید

- `kd_pipeline.py`, `train_corrected_kd.py`, `groupnorm_adapter.py`: کد ثابت‌شدهٔ آزمایش‌ها. داده و GPU محلی لازم است.
- `provided_architecture.py`: فقط تعریف کلاس‌های معماری نوت‌بوک ارسالی؛ آموزش آن نوت‌بوک اجرا نشده است.
- `verify_contracts.py`: آزمون قرارداد split، gap برچسب، ماسک، استقلال EOG و فریز teacher.
- `feature_domain_audit.py`: مطالعهٔ زمانی/فرکانسی و permutation، فقط train/validation.
- `eesm_analysis.py`, `eesm_soft_targets.py`, `download_eesm_pilot.py`: ورود EESM، هم‌زمان‌سازی و هدف دو ارزیاب.
- `protocols/`: splitها و انتخاب فریز‌شده. `reports/training_evidence/`: تاریخچه، معیارها و تنظیمات اجراها.
- `tools/build_review_bundle.py`: بازسازی گزارش‌ها از شواهد محلی؛ `tools/build_project_pdf.py`: تولید PDF با ReportLab، arabic-reshaper و python-bidi و فونت Tahoma.

محیط آزمایش: Python 3.12، PyTorch 2.5.1+cu121، NumPy 2.1.3، SciPy 1.15.2، scikit-learn 1.6.1، XGBoost 3.0.0.
داده‌های خام، cache، checkpointها و predictionهای حجیم در Git نیستند؛ checksum و آمار در گزارش محفوظ‌اند.
اول مسیر دادهٔ Sleep-EDF و cache آزمایش‌های قبلی را فراهم کنید. دستور آموزش توسعه از این پوشه:
`python train_corrected_kd.py --run edf20_corrected_pilot`
گزینه‌های GroupNorm و محدودیت اجرا را با `python train_corrected_kd.py --help` ببینید.
ارزیابی مجدد روی test مجاز به انتخاب تنظیمات تازه نیست؛ marker موجود از تکرار تصادفی جلوگیری می‌کند.

اصل مدارک ارسالی در `mehrshad/external_review/team_20261216` و مقاله در `Books/papers` محفوظ است.
هیچ فایل Ostad تغییر نکرد. بستن چشم معادل خواب یا برچسب N1 فرض نشده است.
