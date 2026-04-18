# Comparison Table

Clean EER for "Ours FP32" is the best EER during training (full-utterance scoring). "Ours INT8" Clean EER is from the robustness sweep (3-second chunk scoring, which is the realistic on-device input length).

| Model                | Params   | Size (MB)   |   Clean EER % | EER@10dB %     | RTF (CPU)   | Peak RAM (MB)   | Source                     |
|:---------------------|:---------|:------------|--------------:|:---------------|:------------|:----------------|:---------------------------|
| ECAPA-TDNN (teacher) | 6.2 M    | ~24         |          1.29 | (not measured) | ~0.011      | ~80             | this work                  |
| Ours FP32            | 0.157 M  | 0.63        |          5.04 | 18.52          | 0.0004      | 53.2            | this work                  |
| Ours INT8            | 0.157 M  | 0.174       |          7.39 | 18.52          | 0.0015      | 52.5            | this work                  |
| SKA-TDNN             | -        | -           |          0.68 | -              | -           | -               | Mun et al. 2023 (cited)    |
| ResNetSE-34          | -        | -           |          1.06 | -              | -           | -               | Chung et al. 2020 (cited)  |
| x-vector             | -        | -           |          3.1  | -              | -           | -               | Snyder et al. 2018 (cited) |
