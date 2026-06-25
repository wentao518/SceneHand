# Table 5. Stage-wise wall-clock breakdown

| Dataset | Variant | Stage | mean | median | std | p25 | p75 | n |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Custom-20 | B1 baseline | load | 0.013 | 0.014 | 0.002 | 0.011 | 0.015 | 20 |
| Custom-20 | B1 baseline | grounding | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 20 |
| Custom-20 | B1 baseline | segmentation | 0.130 | 0.128 | 0.028 | 0.113 | 0.129 | 20 |
| Custom-20 | B1 baseline | geometry | 0.388 | 0.381 | 0.205 | 0.204 | 0.491 | 20 |
| Custom-20 | B1 baseline | hand | 0.144 | 0.115 | 0.090 | 0.108 | 0.124 | 20 |
| Custom-20 | B1 baseline | parse | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 20 |
| Custom-20 | B1 baseline | trajectory | 0.438 | 0.381 | 0.488 | 0.225 | 0.433 | 20 |
| Custom-20 | B1 baseline | render | 1.046 | 1.047 | 0.065 | 1.011 | 1.097 | 17 |
| HO-3D-180 | B1 baseline | load | 0.004 | 0.004 | 0.001 | 0.004 | 0.005 | 180 |
| HO-3D-180 | B1 baseline | grounding | 4.451 | 0.000 | 6.118 | 0.000 | 10.941 | 180 |
| HO-3D-180 | B1 baseline | segmentation | 0.192 | 0.254 | 0.067 | 0.124 | 0.256 | 180 |
| HO-3D-180 | B1 baseline | geometry | 0.150 | 0.146 | 0.068 | 0.127 | 0.162 | 180 |
| HO-3D-180 | B1 baseline | hand | 0.147 | 0.168 | 0.054 | 0.109 | 0.181 | 180 |
| HO-3D-180 | B1 baseline | parse | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 175 |
| HO-3D-180 | B1 baseline | trajectory | 0.358 | 0.369 | 0.093 | 0.349 | 0.396 | 175 |
| HO-3D-180 | B1 baseline | render | 0.990 | 0.963 | 0.189 | 0.867 | 1.132 | 167 |
| Custom-20 | B1 + MANO refinement | load | 0.011 | 0.011 | 0.002 | 0.010 | 0.011 | 20 |
| Custom-20 | B1 + MANO refinement | grounding | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 20 |
| Custom-20 | B1 + MANO refinement | segmentation | 0.130 | 0.127 | 0.023 | 0.124 | 0.128 | 20 |
| Custom-20 | B1 + MANO refinement | geometry | 0.359 | 0.356 | 0.149 | 0.211 | 0.475 | 20 |
| Custom-20 | B1 + MANO refinement | hand | 0.134 | 0.118 | 0.071 | 0.109 | 0.128 | 20 |
| Custom-20 | B1 + MANO refinement | parse | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 20 |
| Custom-20 | B1 + MANO refinement | trajectory | 0.395 | 0.364 | 0.453 | 0.206 | 0.411 | 20 |
| Custom-20 | B1 + MANO refinement | render | 1.062 | 1.062 | 0.061 | 1.036 | 1.086 | 16 |
| HO-3D-180 | B1 + MANO refinement | load | 0.005 | 0.004 | 0.001 | 0.004 | 0.005 | 180 |
| HO-3D-180 | B1 + MANO refinement | grounding | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 180 |
| HO-3D-180 | B1 + MANO refinement | segmentation | 0.146 | 0.126 | 0.052 | 0.123 | 0.128 | 180 |
| HO-3D-180 | B1 + MANO refinement | geometry | 0.158 | 0.155 | 0.061 | 0.140 | 0.175 | 180 |
| HO-3D-180 | B1 + MANO refinement | hand | 0.122 | 0.110 | 0.055 | 0.109 | 0.115 | 180 |
| HO-3D-180 | B1 + MANO refinement | parse | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 175 |
| HO-3D-180 | B1 + MANO refinement | trajectory | 0.403 | 0.416 | 0.113 | 0.384 | 0.448 | 175 |
| HO-3D-180 | B1 + MANO refinement | render | 1.101 | 1.108 | 0.147 | 1.028 | 1.199 | 166 |
| Custom-20 | B1 + structured parsing | load | 0.011 | 0.011 | 0.002 | 0.010 | 0.012 | 20 |
| Custom-20 | B1 + structured parsing | grounding | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 20 |
| Custom-20 | B1 + structured parsing | segmentation | 0.129 | 0.127 | 0.017 | 0.121 | 0.128 | 20 |
| Custom-20 | B1 + structured parsing | geometry | 0.356 | 0.353 | 0.158 | 0.211 | 0.479 | 20 |
| Custom-20 | B1 + structured parsing | hand | 0.134 | 0.120 | 0.069 | 0.110 | 0.125 | 20 |
| Custom-20 | B1 + structured parsing | parse | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 20 |
| Custom-20 | B1 + structured parsing | trajectory | 0.303 | 0.366 | 0.188 | 0.202 | 0.424 | 20 |
| Custom-20 | B1 + structured parsing | render | 1.040 | 1.043 | 0.056 | 1.002 | 1.063 | 16 |
| HO-3D-180 | B1 + structured parsing | load | 0.005 | 0.004 | 0.001 | 0.004 | 0.005 | 180 |
| HO-3D-180 | B1 + structured parsing | grounding | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 180 |
| HO-3D-180 | B1 + structured parsing | segmentation | 0.121 | 0.122 | 0.011 | 0.117 | 0.125 | 180 |
| HO-3D-180 | B1 + structured parsing | geometry | 0.161 | 0.160 | 0.064 | 0.139 | 0.178 | 180 |
| HO-3D-180 | B1 + structured parsing | hand | 0.109 | 0.110 | 0.033 | 0.109 | 0.112 | 180 |
| HO-3D-180 | B1 + structured parsing | parse | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 175 |
| HO-3D-180 | B1 + structured parsing | trajectory | 0.392 | 0.408 | 0.113 | 0.380 | 0.445 | 175 |
| HO-3D-180 | B1 + structured parsing | render | 1.071 | 1.089 | 0.141 | 0.997 | 1.158 | 165 |
| Custom-20 | B1 + min-jerk | load | 0.011 | 0.011 | 0.001 | 0.010 | 0.011 | 20 |
| Custom-20 | B1 + min-jerk | grounding | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 20 |
| Custom-20 | B1 + min-jerk | segmentation | 0.161 | 0.130 | 0.059 | 0.127 | 0.207 | 20 |
| Custom-20 | B1 + min-jerk | geometry | 0.389 | 0.374 | 0.202 | 0.200 | 0.485 | 20 |
| Custom-20 | B1 + min-jerk | hand | 0.163 | 0.118 | 0.088 | 0.110 | 0.198 | 20 |
| Custom-20 | B1 + min-jerk | parse | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 20 |
| Custom-20 | B1 + min-jerk | trajectory | 0.479 | 0.397 | 0.506 | 0.316 | 0.427 | 20 |
| Custom-20 | B1 + min-jerk | render | 1.038 | 1.029 | 0.063 | 0.997 | 1.057 | 20 |
| HO-3D-180 | B1 + min-jerk | load | 0.005 | 0.004 | 0.001 | 0.004 | 0.005 | 180 |
| HO-3D-180 | B1 + min-jerk | grounding | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 180 |
| HO-3D-180 | B1 + min-jerk | segmentation | 0.122 | 0.123 | 0.014 | 0.117 | 0.126 | 180 |
| HO-3D-180 | B1 + min-jerk | geometry | 0.166 | 0.160 | 0.078 | 0.138 | 0.187 | 180 |
| HO-3D-180 | B1 + min-jerk | hand | 0.110 | 0.109 | 0.039 | 0.108 | 0.112 | 180 |
| HO-3D-180 | B1 + min-jerk | parse | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 175 |
| HO-3D-180 | B1 + min-jerk | trajectory | 0.413 | 0.424 | 0.116 | 0.388 | 0.469 | 175 |
| HO-3D-180 | B1 + min-jerk | render | 1.080 | 1.087 | 0.129 | 1.013 | 1.155 | 167 |
| Custom-20 | SceneHand (all) | load | 0.011 | 0.011 | 0.001 | 0.010 | 0.011 | 20 |
| Custom-20 | SceneHand (all) | grounding | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 20 |
| Custom-20 | SceneHand (all) | segmentation | 0.218 | 0.263 | 0.073 | 0.132 | 0.264 | 20 |
| Custom-20 | SceneHand (all) | geometry | 0.389 | 0.377 | 0.211 | 0.218 | 0.476 | 20 |
| Custom-20 | SceneHand (all) | hand | 0.210 | 0.213 | 0.101 | 0.125 | 0.221 | 20 |
| Custom-20 | SceneHand (all) | parse | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 20 |
| Custom-20 | SceneHand (all) | trajectory | 0.526 | 0.399 | 0.543 | 0.331 | 0.471 | 20 |
| Custom-20 | SceneHand (all) | render | 1.072 | 1.062 | 0.093 | 0.995 | 1.121 | 20 |
| HO-3D-180 | SceneHand (all) | load | 0.009 | 0.008 | 0.015 | 0.007 | 0.008 | 180 |
| HO-3D-180 | SceneHand (all) | grounding | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 180 |
| HO-3D-180 | SceneHand (all) | segmentation | 0.166 | 0.126 | 0.063 | 0.123 | 0.256 | 180 |
| HO-3D-180 | SceneHand (all) | geometry | 0.160 | 0.153 | 0.080 | 0.135 | 0.177 | 180 |
| HO-3D-180 | SceneHand (all) | hand | 0.133 | 0.111 | 0.051 | 0.108 | 0.178 | 180 |
| HO-3D-180 | SceneHand (all) | parse | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 175 |
| HO-3D-180 | SceneHand (all) | trajectory | 0.390 | 0.396 | 0.114 | 0.368 | 0.451 | 175 |
| HO-3D-180 | SceneHand (all) | render | 1.075 | 1.062 | 0.139 | 0.989 | 1.170 | 166 |
