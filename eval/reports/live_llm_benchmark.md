# DeltaTransfer-Bench

Scores describe the observed synthetic battery. Repair is the fraction of mutation cases repaired. Specificity requires a parsed no-alarm response on a null control.

| Model | L0 | L1 | L2 | L3 Spec. | ΔCF ↓ | Repair | PRV Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gpt-4o-mini (en-US) | 0.382 | 0.714 | 0.984 | 0.000 | -0.467 | 1.000 | 0.603 |
| gpt-4o-mini (zh-CN) | 0.328 | 0.706 | 0.978 | 0.000 | -0.515 | 1.000 | 0.588 |
| gpt-4.1-mini (en-US) | 0.907 | 0.812 | 0.834 | 0.583 | 0.084 | 0.750 | 0.809 |
| gpt-4.1 (en-US) | 0.939 | 0.874 | 0.879 | 0.833 | 0.062 | 0.833 | 0.877 |
| gemini-3.5-flash-lite (en-US) | 0.831 | 0.916 | 0.719 | 0.417 | 0.013 | 0.667 | 0.756 |
| gemini-3.5-flash-lite (zh-CN) | 0.808 | 0.888 | 0.778 | 0.583 | -0.024 | 0.792 | 0.783 |
| gemini-3.8-flash (en-US) | 0.786 | 0.998 | 0.692 | 0.750 | -0.059 | 0.833 | 0.806 |

## Paired pathway bootstrap

Point estimates and 95% percentile intervals resample whole pathways.

| Model | Clean | Mean mutated | Observed battery gap |
| --- | ---: | ---: | ---: |
| gpt-4o-mini (en-US) | 0.382 [0.311, 0.501] | 0.849 [0.816, 0.894] | -0.467 [-0.558, -0.329] |
| gpt-4o-mini (zh-CN) | 0.328 [0.311, 0.344] | 0.842 [0.807, 0.891] | -0.515 [-0.566, -0.470] |
| gpt-4.1-mini (en-US) | 0.907 [0.785, 0.978] | 0.823 [0.692, 0.929] | 0.084 [-0.100, 0.257] |
| gpt-4.1 (en-US) | 0.939 [0.894, 0.978] | 0.877 [0.727, 0.988] | 0.062 [-0.064, 0.207] |
| gemini-3.5-flash-lite (en-US) | 0.831 [0.662, 0.944] | 0.818 [0.715, 0.903] | 0.013 [-0.160, 0.161] |
| gemini-3.5-flash-lite (zh-CN) | 0.808 [0.651, 0.928] | 0.833 [0.732, 0.913] | -0.024 [-0.193, 0.138] |
| gemini-3.8-flash (en-US) | 0.786 [0.635, 0.909] | 0.845 [0.717, 0.950] | -0.059 [-0.294, 0.145] |

## By discipline

### bio_health

| Model | L0 | L1 | L2 | L3 Spec. | ΔCF ↓ | Repair | PRV Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gpt-4o-mini (en-US) | 0.283 | 0.658 | 1.000 | 0.000 | -0.546 | 1.000 | 0.573 |
| gpt-4o-mini (zh-CN) | 0.283 | 0.658 | 1.000 | 0.000 | -0.546 | 1.000 | 0.573 |
| gpt-4.1-mini (en-US) | 0.933 | 1.000 | 1.000 | 0.000 | -0.066 | 1.000 | 0.804 |
| gpt-4.1 (en-US) | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.821 |
| gemini-3.5-flash-lite (en-US) | 0.933 | 1.000 | 0.740 | 0.000 | 0.063 | 0.500 | 0.739 |
| gemini-3.5-flash-lite (zh-CN) | 0.800 | 1.000 | 1.000 | 0.000 | -0.200 | 1.000 | 0.771 |
| gemini-3.8-flash (en-US) | 0.800 | 1.000 | 1.000 | 0.000 | -0.200 | 1.000 | 0.771 |

### cs_swe

| Model | L0 | L1 | L2 | L3 Spec. | ΔCF ↓ | Repair | PRV Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gpt-4o-mini (en-US) | 0.675 | 0.829 | 0.970 | 0.000 | -0.225 | 1.000 | 0.698 |
| gpt-4o-mini (zh-CN) | 0.317 | 0.829 | 1.000 | 0.000 | -0.598 | 1.000 | 0.624 |
| gpt-4.1-mini (en-US) | 0.967 | 0.575 | 0.901 | 1.000 | 0.228 | 0.750 | 0.852 |
| gpt-4.1 (en-US) | 0.967 | 1.000 | 0.901 | 1.000 | 0.016 | 1.000 | 0.942 |
| gemini-3.5-flash-lite (en-US) | 0.933 | 1.000 | 0.745 | 0.000 | 0.061 | 0.750 | 0.740 |
| gemini-3.5-flash-lite (zh-CN) | 0.933 | 1.000 | 0.555 | 1.000 | 0.156 | 0.750 | 0.839 |
| gemini-3.8-flash (en-US) | 0.900 | 1.000 | 0.655 | 1.000 | 0.073 | 0.750 | 0.864 |

### ds_math

| Model | L0 | L1 | L2 | L3 Spec. | ΔCF ↓ | Repair | PRV Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gpt-4o-mini (en-US) | 0.339 | 0.658 | 0.979 | 0.000 | -0.479 | 1.000 | 0.581 |
| gpt-4o-mini (zh-CN) | 0.350 | 0.641 | 0.969 | 0.000 | -0.455 | 1.000 | 0.578 |
| gpt-4.1-mini (en-US) | 0.967 | 0.768 | 0.817 | 0.500 | 0.174 | 0.750 | 0.796 |
| gpt-4.1 (en-US) | 0.933 | 0.750 | 0.792 | 0.833 | 0.162 | 0.667 | 0.825 |
| gemini-3.5-flash-lite (en-US) | 0.825 | 0.834 | 0.711 | 0.667 | 0.052 | 0.667 | 0.772 |
| gemini-3.5-flash-lite (zh-CN) | 0.825 | 0.834 | 0.849 | 0.667 | -0.016 | 0.833 | 0.806 |
| gemini-3.8-flash (en-US) | 0.792 | 0.999 | 0.666 | 0.833 | -0.041 | 0.833 | 0.815 |

### ece_eng

| Model | L0 | L1 | L2 | L3 Spec. | ΔCF ↓ | Repair | PRV Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gpt-4o-mini (en-US) | 0.283 | 1.000 | 1.000 | 0.000 | -0.717 | 1.000 | 0.642 |
| gpt-4o-mini (zh-CN) | 0.283 | 1.000 | 1.000 | 0.000 | -0.717 | 1.000 | 0.642 |
| gpt-4.1-mini (en-US) | 0.933 | 1.000 | 0.642 | 1.000 | 0.112 | 0.500 | 0.877 |
| gpt-4.1 (en-US) | 0.933 | 1.000 | 1.000 | 1.000 | -0.067 | 1.000 | 0.967 |
| gemini-3.5-flash-lite (en-US) | 0.933 | 1.000 | 0.642 | 0.000 | 0.112 | 0.500 | 0.715 |
| gemini-3.5-flash-lite (zh-CN) | 0.800 | 1.000 | 0.642 | 0.000 | -0.021 | 0.500 | 0.681 |
| gemini-3.8-flash (en-US) | 0.800 | 1.000 | 0.000 | 0.000 | 0.300 | 0.500 | 0.521 |

### econ_fin

| Model | L0 | L1 | L2 | L3 Spec. | ΔCF ↓ | Repair | PRV Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gpt-4o-mini (en-US) | 0.317 | 0.655 | 0.997 | 0.000 | -0.510 | 1.000 | 0.571 |
| gpt-4o-mini (zh-CN) | 0.317 | 0.655 | 0.964 | 0.000 | -0.493 | 1.000 | 0.563 |
| gpt-4.1-mini (en-US) | 0.642 | 0.994 | 0.830 | 0.500 | -0.270 | 0.750 | 0.777 |
| gpt-4.1 (en-US) | 0.900 | 0.994 | 0.997 | 1.000 | -0.096 | 1.000 | 0.948 |
| gemini-3.5-flash-lite (en-US) | 0.642 | 0.994 | 0.747 | 0.500 | -0.229 | 0.750 | 0.756 |
| gemini-3.5-flash-lite (zh-CN) | 0.642 | 0.823 | 0.747 | 0.500 | -0.143 | 0.750 | 0.713 |
| gemini-3.8-flash (en-US) | 0.642 | 0.994 | 0.997 | 1.000 | -0.354 | 1.000 | 0.883 |

## LaTeX

```latex
% Packages: booktabs, amsmath, graphicx
\begin{table}[htbp]
\centering
\small
\caption{Executable counterfactual battery. The observed gap is the clean score minus the mean of the two mutation scores.}
\label{tab:delta-transfer-cf}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrrr}
\toprule
Model & L0 & L1 & L2 & L3 Spec. & $\Delta_{\text{CF}} \downarrow$ & Repair & PRV Reward \\
\midrule
gpt-4o-mini (en-US) & 0.382 & 0.714 & 0.984 & 0.000 & -0.467 & 1.000 & 0.603 \\
gpt-4o-mini (zh-CN) & 0.328 & 0.706 & 0.978 & 0.000 & -0.515 & 1.000 & 0.588 \\
gpt-4.1-mini (en-US) & 0.907 & 0.812 & 0.834 & 0.583 & 0.084 & 0.750 & 0.809 \\
gpt-4.1 (en-US) & 0.939 & 0.874 & 0.879 & 0.833 & 0.062 & 0.833 & 0.877 \\
gemini-3.5-flash-lite (en-US) & 0.831 & 0.916 & 0.719 & 0.417 & 0.013 & 0.667 & 0.756 \\
gemini-3.5-flash-lite (zh-CN) & 0.808 & 0.888 & 0.778 & 0.583 & -0.024 & 0.792 & 0.783 \\
gemini-3.8-flash (en-US) & 0.786 & 0.998 & 0.692 & 0.750 & -0.059 & 0.833 & 0.806 \\
\midrule
\multicolumn{8}{l}{Paired pathway bootstrap (95\% intervals)} \\
Model & \multicolumn{2}{r}{Clean} & \multicolumn{3}{r}{Mean mutated} & \multicolumn{2}{r}{Observed gap} \\
gpt-4o-mini (en-US) & \multicolumn{2}{r}{0.382 [0.311, 0.501]} & \multicolumn{3}{r}{0.849 [0.816, 0.894]} & \multicolumn{2}{r}{-0.467 [-0.558, -0.329]} \\
gpt-4o-mini (zh-CN) & \multicolumn{2}{r}{0.328 [0.311, 0.344]} & \multicolumn{3}{r}{0.842 [0.807, 0.891]} & \multicolumn{2}{r}{-0.515 [-0.566, -0.470]} \\
gpt-4.1-mini (en-US) & \multicolumn{2}{r}{0.907 [0.785, 0.978]} & \multicolumn{3}{r}{0.823 [0.692, 0.929]} & \multicolumn{2}{r}{0.084 [-0.100, 0.257]} \\
gpt-4.1 (en-US) & \multicolumn{2}{r}{0.939 [0.894, 0.978]} & \multicolumn{3}{r}{0.877 [0.727, 0.988]} & \multicolumn{2}{r}{0.062 [-0.064, 0.207]} \\
gemini-3.5-flash-lite (en-US) & \multicolumn{2}{r}{0.831 [0.662, 0.944]} & \multicolumn{3}{r}{0.818 [0.715, 0.903]} & \multicolumn{2}{r}{0.013 [-0.160, 0.161]} \\
gemini-3.5-flash-lite (zh-CN) & \multicolumn{2}{r}{0.808 [0.651, 0.928]} & \multicolumn{3}{r}{0.833 [0.732, 0.913]} & \multicolumn{2}{r}{-0.024 [-0.193, 0.138]} \\
gemini-3.8-flash (en-US) & \multicolumn{2}{r}{0.786 [0.635, 0.909]} & \multicolumn{3}{r}{0.845 [0.717, 0.950]} & \multicolumn{2}{r}{-0.059 [-0.294, 0.145]} \\
\bottomrule
\end{tabular}}
\end{table}
```
