# گزارش LOSO دادهٔ EESM23

این فقط آزمون کوتاه اتصال مدل‌های واقعی است و دقت پژوهشی محسوب نمی‌شود.

|مدل و بذر|AP میانگین±SD|Macro-F1 میانگین±SD|N1-F1 میانگین±SD|تعداد افراد|
|---|---|---|---|---|
|kd_raw_0/temperature/argmax|20.82 ± 0.00|13.02 ± 0.00|42.86 ± 0.00|1|
|kd_control_433/temperature/argmax|27.15 ± 0.00|3.64 ± 0.00|0.00 ± 0.00|1|
|kd_control_434/temperature/argmax|28.53 ± 0.00|9.74 ± 0.00|15.38 ± 0.00|1|
|kd_control_435/temperature/argmax|21.45 ± 0.00|12.00 ± 0.00|20.00 ± 0.00|1|
|kd_alpha_direct_433/temperature/argmax|27.84 ± 0.00|3.64 ± 0.00|0.00 ± 0.00|1|
|kd_alpha_direct_434/temperature/argmax|28.53 ± 0.00|7.29 ± 0.00|15.38 ± 0.00|1|
|kd_alpha_direct_435/temperature/argmax|22.07 ± 0.00|12.00 ± 0.00|20.00 ± 0.00|1|
|kd_full_dynamic_433/temperature/argmax|27.15 ± 0.00|3.64 ± 0.00|0.00 ± 0.00|1|
|kd_full_dynamic_434/temperature/argmax|26.26 ± 0.00|5.08 ± 0.00|14.29 ± 0.00|1|
|kd_full_dynamic_435/temperature/argmax|24.18 ± 0.00|15.72 ± 0.00|20.00 ± 0.00|1|

CSV شامل تمام افراد، دو وضعیت کالیبراسیون، آستانهٔ ثابت و آستانهٔ انتخاب‌شده فقط از validation است. JSON شامل فاصلهٔ اطمینان ۱۰۰۰۰ bootstrap افراد و اختلاف زوجی مدل‌هاست. اعداد بذرها جدا گزارش می‌شوند.
