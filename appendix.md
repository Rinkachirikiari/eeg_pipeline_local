# Appendix

This appendix provides complementary results to the main manuscript, including model accuracy comparisons and post-hoc statistical analyses.

All figures are stored in the `figures/` folder.

---

## 1. Cross-Participant Model Accuracies

<div align="center">
  <img src="figures/boxplots_cross.png" alt="Cross-Participant Boxplots" width="600"/>
</div>
 
The numbers on the x-axis correspond to the following models:  
(1) CSP+SVM, (2) MDM, (3) TSLR, (4) ShallowFBCSPNet, (5) Deep4Net, (6) EEGNetv4, (7) EEGConformer, (8) GGN.

---

## 2. Within-Participant Model Accuracies

<div align="center">
  <img src="figures/boxplots_within.png" alt="Within-Participant Boxplots" width="600"/>
</div>

The numbers on the x-axis correspond to the same model order as above.

---

## 3. ANOVA Results - Cross-Participant Evaluation

<div align="center">
  <img src="figures/ANOVA_cross.jpg" alt="ANOVA Cross-Participant Results" width="500"/>
</div>

**Interpretation:**  
The ANOVA revealed a statistically significant effect of the model type on classification accuracy (F = 104.610, p < 0.001). Post-hoc Tukey HSD tests showed that GGN significantly outperformed several models (e.g., CSP, Shallow, Conformer), confirming the robustness of graph-based modeling for cross-participant generalization.

---

## 4. ANOVA Results - Within-Participant Evaluation

<div align="center">
  <img src="figures/ANOVA_within.jpg" alt="ANOVA Within-Participant Results" width="500"/>
</div>

**Interpretation:**  
The ANOVA for within-participant evaluation also indicated a significant effect of model type (F = 254.968, p < 0.001). However, differences between models were generally smaller, reflecting that most methods performed very well when trained and tested on the same participant.

---

## 5. Pairwise t-test Results - Within-Participant Evaluation

<div align="center">
  <img src="figures/Pair-test Within.png" alt="Pair-test Within" width="500"/>
</div>

**Interpretation:** 
To assess the statistical significance of performance differences between models in the within-subject setting, we conducted pairwise paired t-tests across 108 subjects. For each model pair, we compared test accuracies obtained from the same subjects to control for inter-subject variability. A total of 28 comparisons were made across 8 models.

The results reveal several statistically significant differences ($p < 0.05$). For instance, shallow architectures significantly outperformed EEGNet ($t = -16.92$, $p < 0.0001$), and GGN consistently outperformed all other baselines, including conformer ($t = -21.80$, $p < 0.0001$) and MDM ($t = -42.23$, $p < 0.0001$). In contrast, no significant difference was observed between EEGNet and DeepNet ($t = -0.55$, $p = 0.58$), or between shallow and MDM ($t = -2.09$, $p = 0.038$), although the latter was marginally significant.

These tests support the robustness of certain architectures (e.g., GGN, shallow) and confirm that model differences observed in average performance are also statistically grounded across subjects.
---

## 6. Pairwise t-test Results - Cross-Participant Evaluation

<div align="center">
  <img src="figures/Pair-test Cross.png" alt="Pair-test Cross" width="500"/>
</div>

\subsection*{Paired t-test analysis (Cross-Subject setting)}

**Interpretation:** 
The results confirm that many differences between models are highly significant ($p < 0.001$). For instance, GGN significantly outperformed models like TSLR ($t = 13.49$, $p < 0.0001$) and MDM ($t = 14.75$, $p < 0.0001$). However, no significant difference was found between GGN and DeepNet ($t = -0.39$, $p = 0.70$), suggesting that these two models perform comparably across subjects.

This result is particularly notable, as DeepNet appears to be the only architecture matching GGN’s performance in a statistically indistinguishable way, despite GGN's consistent superiority over other baselines.




## 7. Validation Loss Evolution: GGN vs Deep4Net

<div align="center">
  <img src="figures/Learning Curves.png" alt="Validation Loss GGN vs Deep4Net" width="700"/>
</div>

**Interpretation:**  
The validation loss evolution curves on a succesful participant (98% acc) show that GGN achieves consistently lower validation loss compared to Deep4Net across epochs, suggesting better generalization and more stable learning. In contrast, Deep4Net quickly plateaus and shows signs of overfitting, as indicated by higher and stagnating validation loss values despite continued training.

---
