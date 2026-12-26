# End-to-end agent evaluation

Confidence threshold 0.91, top-k 6, evidence: best distance <= 0.48, >= 3 passages with distance <= 0.6.

## Summary (normal knowledge base)

| Metric | Value |
|---|---|
| n_images | 30 |
| n_classes | 10 |
| classification_accuracy_all | 0.9667 |
| n_confident | 28 |
| n_uncertain | 2 |
| accuracy_of_confident | 1.0 |
| uncertain_that_were_wrong | 1 |
| uncertain_that_were_correct | 1 |
| wrong_but_confident (wrong-animal reports) | 0 |
| report_types | {'grounded': 28, 'uncertain': 2} |
| retrieval_precision_vs_predicted (grounded) | 1.0 |
| retrieval_precision_vs_true (grounded) | 1.0 |
| report_completeness (grounded) | 1.0 |
| transition_correctness | 1.0 |
| time_first_run_s (includes model loading) | 2.668 |
| time_mean_s (excluding first) | 0.0427 |
| time_median_s (excluding first) | 0.044 |
| time_max_s (excluding first) | 0.055 |

## Per-class

| true_label | images | correct | mean_confidence | grounded | uncertain |
|---|---|---|---|---|---|
| Butterfly | 3 | 3 | 0.9850 | 3 | 0 |
| Cat | 3 | 3 | 0.9960 | 3 | 0 |
| Chicken | 3 | 3 | 0.9980 | 3 | 0 |
| Cow | 3 | 2 | 0.8920 | 2 | 1 |
| Dog | 3 | 3 | 1.0000 | 3 | 0 |
| Elephant | 3 | 3 | 0.9990 | 3 | 0 |
| Horse | 3 | 3 | 1.0000 | 3 | 0 |
| Sheep | 3 | 3 | 0.8470 | 2 | 1 |
| Spider | 3 | 3 | 1.0000 | 3 | 0 |
| Squirrel | 3 | 3 | 1.0000 | 3 | 0 |

## Successful behavior (examples)

| image | true_label | predicted_label | confidence | report_type | path |
|---|---|---|---|---|---|
| Cat_1842.jpg | Cat | Cat | 1.0000 | grounded | classify_image > check_prediction > retrieve_information > check_evidence > generate_report > finish |
| Cow_6070.jpg | Cow | Cow | 1.0000 | grounded | classify_image > check_prediction > retrieve_information > check_evidence > generate_report > finish |
| Dog_8224.jpg | Dog | Dog | 1.0000 | grounded | classify_image > check_prediction > retrieve_information > check_evidence > generate_report > finish |
| Cow_6361.jpg | Cow | Cow | 1.0000 | grounded | classify_image > check_prediction > retrieve_information > check_evidence > generate_report > finish |
| Sheep_17306.jpg | Sheep | Sheep | 1.0000 | grounded | classify_image > check_prediction > retrieve_information > check_evidence > generate_report > finish |

## Limitations / failures

### Wrong prediction passed as confident (report about the wrong animal)

_None._

### Uncertain predictions (no facts presented)

| image | true_label | predicted_label | confidence | report_type | path | correct |
|---|---|---|---|---|---|---|
| Cow_7269.jpg | Cow | Sheep | 0.6770 | uncertain | classify_image > check_prediction > uncertain_report > finish | False |
| Sheep_17098.jpg | Sheep | Sheep | 0.5407 | uncertain | classify_image > check_prediction > uncertain_report > finish | True |

## Knowledge-gap check (Elephant removed from the knowledge base)

| Metric | Value |
|---|---|
| collection | animal_explorer_kb_no_elephant |
| n_images | 3 |
| n_confidently_predicted_as_removed_animal | 3 |
| no_evidence_reports | 3 |
| fallback_used | 3 |
| missing_evidence_handled | True |
| note | images misclassified as another animal still get (wrong-animal) evidence, so they never reach the gap |
| transition_correctness | 1.0 |

| image | true_label | predicted_label | confidence | report_type | path | retrieval_attempts |
|---|---|---|---|---|---|---|
| Elephant_12436.jpg | Elephant | Elephant | 0.9963 | no_evidence | classify_image > check_prediction > retrieve_information > check_evidence > fallback_retrieval > check_evidence > no_evidence_report > finish | 2 |
| Elephant_13309.jpg | Elephant | Elephant | 1.0000 | no_evidence | classify_image > check_prediction > retrieve_information > check_evidence > fallback_retrieval > check_evidence > no_evidence_report > finish | 2 |
| Elephant_13319.jpg | Elephant | Elephant | 0.9998 | no_evidence | classify_image > check_prediction > retrieve_information > check_evidence > fallback_retrieval > check_evidence > no_evidence_report > finish | 2 |
