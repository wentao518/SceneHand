# A6: Without Instruction-Conditioned Parsing Compared with Main

| metric | main local parser | A6 fixed reach-grasp | delta main - A6 |
|---|---:|---:|---:|
| Strict IFA | 0.700 | 0.700 | 0.000 |
| Normalized IFA | 0.900 | 0.900 | 0.000 |
| Pipeline success | 19/20 | 19/20 | 0 |
| F7 failures | 0 | 0 | 0 |
| Mean inference time | 38.167 s | 25.494 s | +12.673 s |

| sample | main primitive sequence | A6 sequence | semantic difference |
|---|---|---|---|
| sample_03 | approach, grasp, rotate, retreat | approach, grasp, lift, retreat | open/rotate lost |
| sample_06 | approach, grasp, pull, retreat | approach, grasp, lift, retreat | pull lost |
| sample_08 | approach, grasp, rotate, retreat | approach, grasp, lift, retreat | faucet rotation lost |
| sample_17 | approach, grasp, pull, retreat | approach, grasp, lift, retreat | unplug/pull lost |
| sample_19 | approach, grasp, lift, move, retreat | approach, grasp, lift, retreat | move phase lost |

The other 14 samples reaching Stage 6 use the same four primitives in both
runs; `sample_11` fails before parsing.

**Honest assessment:** A6 preserves coarse IFA and robustness but removes
instruction-specific action semantics in 5/19 parsed samples. Because main was
run with `parser_backend=local`, this supports structured parsing, not a claim
that a remote LLM is necessary. DC3's parsing evidence is qualitative and is
weaker than its min-jerk evidence.
