# گزارش LOSO دادهٔ EESM23

این فقط آزمون کوتاه اتصال مدل‌های واقعی است و دقت پژوهشی محسوب نمی‌شود.

|مدل و بذر|AP میانگین±SD|Macro-F1 میانگین±SD|N1-F1 میانگین±SD|تعداد افراد|
|---|---|---|---|---|
|kd_raw_0/temperature/argmax|17.60 ± 0.00|11.75 ± 0.00|42.11 ± 0.00|1|
|kd_control_433/temperature/argmax|18.39 ± 0.00|1.90 ± 0.00|0.00 ± 0.00|1|
|kd_control_434/temperature/argmax|19.17 ± 0.00|5.08 ± 0.00|14.29 ± 0.00|1|
|kd_control_435/temperature/argmax|22.65 ± 0.00|16.06 ± 0.00|38.10 ± 0.00|1|
|kd_alpha_direct_433/temperature/argmax|16.72 ± 0.00|1.90 ± 0.00|0.00 ± 0.00|1|
|kd_alpha_direct_434/temperature/argmax|18.40 ± 0.00|5.02 ± 0.00|13.33 ± 0.00|1|
|kd_alpha_direct_435/temperature/argmax|22.65 ± 0.00|16.06 ± 0.00|38.10 ± 0.00|1|
|kd_full_dynamic_433/temperature/argmax|17.01 ± 0.00|2.11 ± 0.00|0.00 ± 0.00|1|
|kd_full_dynamic_434/temperature/argmax|18.47 ± 0.00|5.02 ± 0.00|13.33 ± 0.00|1|
|kd_full_dynamic_435/temperature/argmax|22.65 ± 0.00|16.06 ± 0.00|38.10 ± 0.00|1|

CSV شامل تمام افراد، دو وضعیت کالیبراسیون، آستانهٔ ثابت و آستانهٔ انتخاب‌شده فقط از validation است. JSON شامل فاصلهٔ اطمینان ۱۰۰۰۰ bootstrap افراد و اختلاف زوجی مدل‌هاست. اعداد بذرها جدا گزارش می‌شوند.
