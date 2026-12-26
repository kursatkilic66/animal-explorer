# Agent on classifier failure cases (test split)

precision_vs_true = share of retrieved passages about the animal actually in the image.

| image | case | true_label | predicted_label | confidence | report_type | precision_vs_predicted | precision_vs_true | report_file |
|---|---|---|---|---|---|---|---|---|
| Butterfly_as_Dog_545.png | confident_error | Butterfly | Dog | 1.0000 | grounded | 1.0000 | 0.0000 | results/sample_reports/Butterfly_as_Dog_545.md |
| Horse_as_Cow_13772.png | confident_error | Horse | Cow | 1.0000 | grounded | 1.0000 | 0.0000 | results/sample_reports/Horse_as_Cow_13772.md |
| Dog_as_Horse_11561.png | confident_error | Dog | Horse | 0.9999 | grounded | 1.0000 | 0.0000 | results/sample_reports/Dog_as_Horse_11561.md |
| Cat_as_Dog_2694.png | confident_error | Cat | Dog | 0.9998 | grounded | 1.0000 | 0.0000 | results/sample_reports/Cat_as_Dog_2694.md |
| Squirrel_as_Spider_22626.png | confident_error | Squirrel | Spider | 0.9995 | grounded | 1.0000 | 0.0000 | results/sample_reports/Squirrel_as_Spider_22626.md |
| Cow_as_Cow_5984.png | uncertain | Cow | Cow | 0.2916 | uncertain | nan | nan | results/sample_reports/Cow_as_Cow_5984.md |
| Chicken_as_Chicken_4566.png | uncertain | Chicken | Chicken | 0.3466 | uncertain | nan | nan | results/sample_reports/Chicken_as_Chicken_4566.md |
| Dog_as_Dog_8303.png | uncertain | Dog | Dog | 0.3662 | uncertain | nan | nan | results/sample_reports/Dog_as_Dog_8303.md |
