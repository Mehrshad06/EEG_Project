# گزارش LOSO دادهٔ EESM23

این فقط آزمون کوتاه اتصال مدل‌های واقعی است و دقت پژوهشی محسوب نمی‌شود.

|مدل و بذر|AP میانگین±SD|Macro-F1 میانگین±SD|N1-F1 میانگین±SD|تعداد افراد|
|---|---|---|---|---|
|kd_raw_0/temperature/argmax|19.45 ± 0.00|11.67 ± 0.00|33.33 ± 0.00|1|
|kd_control_433/temperature/argmax|19.68 ± 0.00|7.37 ± 0.00|23.53 ± 0.00|1|
|kd_control_434/temperature/argmax|26.62 ± 0.00|12.67 ± 0.00|30.00 ± 0.00|1|
|kd_control_435/temperature/argmax|22.05 ± 0.00|12.11 ± 0.00|32.00 ± 0.00|1|
|kd_alpha_direct_433/temperature/argmax|20.63 ± 0.00|7.37 ± 0.00|23.53 ± 0.00|1|
|kd_alpha_direct_434/temperature/argmax|24.53 ± 0.00|12.47 ± 0.00|31.58 ± 0.00|1|
|kd_alpha_direct_435/temperature/argmax|22.50 ± 0.00|12.82 ± 0.00|30.77 ± 0.00|1|
|kd_full_dynamic_433/temperature/argmax|21.53 ± 0.00|7.37 ± 0.00|23.53 ± 0.00|1|
|kd_full_dynamic_434/temperature/argmax|26.39 ± 0.00|14.57 ± 0.00|42.11 ± 0.00|1|
|kd_full_dynamic_435/temperature/argmax|22.05 ± 0.00|12.82 ± 0.00|30.77 ± 0.00|1|

CSV شامل تمام افراد، دو وضعیت کالیبراسیون، آستانهٔ ثابت و آستانهٔ انتخاب‌شده فقط از validation است. JSON شامل فاصلهٔ اطمینان ۱۰۰۰۰ bootstrap افراد و اختلاف زوجی مدل‌هاست. اعداد بذرها جدا گزارش می‌شوند.
