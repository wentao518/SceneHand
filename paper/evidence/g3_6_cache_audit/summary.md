# G3.6 Cached Field Audit

This audit reads cached outputs only. It does not run the main pipeline or any new experiment.

- Samples in GT label file: 20
- Recovered predicted labels: 19/20
- Strict cached-label IFA: 11/20
- Stage replay complete/all-success samples: 20/20
- Grounding final bbox available: 20/20
- Proxy masks attached: 20/20
- True GT masks attached: 0/20
- Manual GT bboxes: 0/20
- Samples with `pipeline_metrics.json`: 4/20

Reusable with caveats:
- Cached strict and normalized IFA can be reported as cached-label analysis.
- Field availability and missing-data counts are reusable for the paper's dataset/evaluation limitations section.
- G2 stage logs are reusable as infrastructure evidence, not as a fresh main-pipeline success-rate experiment.

Not paper-grade:
- Proxy-mask or placeholder-bbox GA.
- Failure distribution from cached replay as a task success claim.
- Runtime averages from incomplete cached pipeline metrics unless labeled as a cached subset.
