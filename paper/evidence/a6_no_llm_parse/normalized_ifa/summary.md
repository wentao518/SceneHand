# G3.5 Normalized IFA Analysis

Source: cached recovered predicted labels only. The main pipeline and canonical strict IFA metric were not modified.

- Samples: 20
- Recovered predicted labels: 19/20
- Missing predicted labels: sample_11
- Strict IFA: 14/20 = 0.700
- Normalized IFA, missing counted incorrect: 18/20 = 0.900
- Normalized IFA on recovered labels only: 18/19 = 0.947

| sample | GT | predicted | strict | normalized | equivalence |
|---|---|---|---:|---:|---|
| sample_01 | sprite | bottle | False | True | instance_to_container_category |
| sample_02 | orange | orange | True | True | missing_prediction_not_normalized |
| sample_03 | laptop | Mac laptop | False | True | brand_modifier |
| sample_04 | vase | vase | True | True | exact |
| sample_05 | magnetic stone | the black magnetic stone | False | False | attribute_modifier |
| sample_06 | key | key | True | True | exact |
| sample_07 | umbrella | umbrella | True | True | exact |
| sample_08 | faucet | faucet handle | False | True | affordance_part |
| sample_09 | teapot | teapot | True | True | exact |
| sample_10 | coke | Coke | True | True | instance_to_container_category |
| sample_11 | door | MISSING | False | False | affordance_part |
| sample_12 | mouse | mouse | True | True | exact |
| sample_13 | water cup | water cup | True | True | exact |
| sample_14 | electric fan | electric fan | True | True | exact |
| sample_15 | headphones | headphones | True | True | exact |
| sample_16 | trash can | trash can | True | True | exact |
| sample_17 | charger | charger | True | True | referential_phrase |
| sample_18 | marker | red whiteboard marker | False | True | attribute_modifier |
| sample_19 | cardboard box | cardboard box | True | True | exact |
| sample_20 | clothes hanger | clothes hanger | True | True | exact |

Interpretation: normalized IFA removes semantic granularity false negatives such as brand modifiers, visual attributes, and manipulated affordance parts. It does not fill the unrecovered `sample_02` label.
