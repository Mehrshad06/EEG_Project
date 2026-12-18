# مقایسهٔ آموزش کامل، مدل‌های قبلی و EESM

پیشرفت ثبت‌شده: 9 از ۶۰ آموزش CV کامل؛ 3 از ۲۰fold کامل؛ 19 از ۲۰ شب EESM آماده. این شمارنده شامل امتیاز test نیست.

وضعیت اجرای ۲۰fold: **در حال اجرا؛ عدد نهایی هنوز موجود نیست**؛ EESM23: **هنوز تکمیل نشده**.

آزمایش اصلی ۲۰fold شامل ۶۰ آموزش (سه مدل × ۲۰fold)، هر بار ۱۶ فرد train، سه val و یک test است. همهٔ شب‌های هر فرد کنار هم‌اند؛ سقف ۴۰ epoch، patience=8، batch=4 و انتخاب checkpoint فقط با macro-F1 اعتبارسنجی است. test هر fold تا فریز تمام ۶۰ checkpoint خوانده نمی‌شود. این cohort قبلاً در پروژه دیده شده؛ اعداد بازتولید مستقل خارجی نیستند.

EESM23 شامل ۲۰ شب زوج گوش/PSG از ۱۰ فرد است؛ تقسیم ثابت ۶train/۲val/۲test. student تنها RT-LT و teacher از C4-M1 با جایگزین C3-M2 بر اساس QC و EOG دارد؛ مدل از صفر آموزش می‌بیند. آمار نرمال‌سازی فقط از train است. پیش‌پردازش آفلاین، فیلتر ۰٫۳–۴۰هرتز، نرخ ۱۰۰هرتز و اپک۳۰ثانیه است. دو تریگر پایانی برای هم‌زمان‌سازی شب استفاده و خارج از آن حذف می‌شود؛ تریگرهای مقدماتی ویدئو ناسازگار بودند. انتخابگر stage یا تنظیم مدل از test استفاده نمی‌کند.

جدول گروه‌های مستقل را کنار هم نشان می‌دهد؛ رتبه‌بندی مشترک آن‌ها معتبر نیست. teacher چندورودی و student تک‌ورودی‌اند؛ مقایسهٔ مستقیم اثر KD بین دو student در یک گروه انجام می‌شود. دو فرد آزمون EESM برای ادعای تعمیم جمعیتی کافی نیست.

|پروتکل|مدل|دقت٪|MF1٪|N1-F1٪|وضعیت|
|---|---|---|---|---|---|
|EDF20 nested20 16/3/1|GN/teacher|—|—|—|RUNNING; no outer scores released|
|EDF20 nested20 16/3/1|GN/student_ce|—|—|—|RUNNING; no outer scores released|
|EDF20 nested20 16/3/1|GN/student_kd|—|—|—|RUNNING; no outer scores released|
|EESM23 6/2/2 subjects|GN/teacher|—|—|—|PENDING; preparation/training/test not all complete|
|EESM23 6/2/2 subjects|GN/student_ce|—|—|—|PENDING; preparation/training/test not all complete|
|EESM23 6/2/2 subjects|GN/student_kd|—|—|—|PENDING; preparation/training/test not all complete|
|EDF20 fixed12/4/4 pilot|BN/teacher|83.66|79.97|58.51|historical pilot; max12epochs; exposed cohort|
|EDF20 fixed12/4/4 pilot|BN/student_ce|75.00|70.31|41.68|historical pilot; max12epochs; exposed cohort|
|EDF20 fixed12/4/4 pilot|BN/student_kd|77.04|72.11|47.69|historical pilot; max12epochs; exposed cohort|
|EDF20 fixed12/4/4 pilot|BN/student_focal_cl|74.58|70.19|41.94|historical pilot; max12epochs; exposed cohort|
|EDF20 fixed12/4/4 pilot|BN/student_kd_focal_cl|76.65|70.93|43.54|historical pilot; max12epochs; exposed cohort|
|EDF20 fixed12/4/4 pilot|GN/teacher|78.44|74.22|56.63|historical pilot; max12epochs; exposed cohort|
|EDF20 fixed12/4/4 pilot|GN/student_ce|78.00|73.43|50.73|historical pilot; max12epochs; exposed cohort|
|EDF20 fixed12/4/4 pilot|GN/student_kd|76.23|69.37|43.12|historical pilot; max12epochs; exposed cohort|
|EDF20 fixed12/4/4 pilot|GN/student_focal_cl|77.43|73.10|51.01|historical pilot; max12epochs; exposed cohort|
|EDF20 fixed12/4/4 pilot|GN/student_kd_focal_cl|76.64|70.02|44.35|historical pilot; max12epochs; exposed cohort|
|Historical holdout SC+ST|ours_alpha|79.44|76.03|49.57|historical; previously exposed holdout|
|Historical holdout SC+ST|boundary_gru20|80.46|77.08|52.24|historical; previously exposed holdout|
|Historical holdout SC+ST|boundary_gru20__base_raw|80.46|77.08|52.24|historical; previously exposed holdout|
|Historical holdout SC+ST|boundary_gru20__base_HMM|80.35|76.75|51.62|historical; previously exposed holdout|
|Historical holdout SC+ST|boundary_gru20__base_mean|80.10|76.44|51.13|historical; previously exposed holdout|
|Historical holdout SC+ST|boundary_gru20__base_entropy_blend|80.51|77.00|52.02|historical; previously exposed holdout|
|Historical holdout SC+ST|boundary_gru20__base_causal_mean|79.35|75.69|49.60|historical; previously exposed holdout|

کل ۸۲ ردیف در all_protocol_results.csv است؛ مقدارهای CSV کسر۰تا۱ هستند. جدول شامل ۶۶ ردیف تاریخی، ۱۰ پایلوت و شش ردیف جدید است؛ تا اتمام اجراها خانه‌های جدید خالی‌اند.

منابع: [دادهٔ رسمی EESM23](https://openneuro.org/datasets/ds005178)، نسخهٔ متادیتا a57deb78cf1294497db88d73aaed06813850f236. کدهای قبلی و Ostad تغییر نکرده‌اند.
