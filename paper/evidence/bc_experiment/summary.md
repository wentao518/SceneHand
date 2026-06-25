# Behavior Cloning Feasibility Summary

This experiment trains a minimal MLP behavior-cloning head from frozen image/text
features to a 24-frame 6-DoF end-effector trajectory target.

- Extracted usable successful samples: 186.
- Seed-42 random held-out MAE: 6.37 cm per frame.
- Training-mean trajectory baseline MAE: 9.89 cm.
- Trajectory shape cosine similarity: 0.449.
- Custom-20 domain-heldout diagnostic MAE: 6.01 cm
  versus mean baseline 19.13 cm.

Interpretation: the generated trajectories have learnable structure under a
small supervised model on a seed-held-out split. The Custom-20 domain-heldout
diagnostic is reported separately and should not be used as the learnability
claim in the absence of the requested pretrained encoders. Current logs did not
retain dense trajectory tensors for all runs, so targets are reconstructed from
logged wrist/object/keyframe summaries unless a dense artifact is present.

## Encoder upgrade

After installing `torchvision` and `sentence-transformers`, the BC run used
`torchvision_resnet18_imagenet` for image features and
`sentence_transformers_all-MiniLM-L6-v2` for instruction features.

- New seed-42 random held-out MAE: 6.37 cm per frame.
- New trajectory shape cosine similarity: 0.449.
- Previous fallback MAE: 8.48 cm per frame; improvement: 2.11 cm.
- Previous fallback cosine similarity: 0.469; change: -0.020.
- Custom-20 domain-heldout diagnostic MAE: 6.01 cm, versus 6.76 cm with fallback features.

Claim calibration: the upgraded BC result remains **supported** rather than
strongly supported, because the primary held-out MAE is in the 5-7 cm range.
It is evidence that the generated trajectories are learnable as imitation
data, but should not be framed as direct robot teleoperation precision.
