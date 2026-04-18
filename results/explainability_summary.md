# Explainability

We used gradient x input saliency (`|d cos(e_a, e_b) / d logmel_a|`) as a lightweight alternative to SHAP's `GradientExplainer`, which proved unstable at this model size. The saliency maps highlight the log-Mel regions whose perturbation most changes the similarity score between a pair of utterances from the same speaker. In most cases, energy concentrates on voiced regions and low-to-mid mel bins (0 - 40), consistent with the formant-range speaker cues ECAPA-TDNN is known to rely on.

Plots: `results/shap_pair_0.png`, `shap_pair_1.png`, `shap_pair_2.png`.
