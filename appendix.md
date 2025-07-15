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

---

## 6. Pairwise t-test Results - Cross-Participant Evaluation

<div align="center">
  <img src="figures/Pair-test Cross.png" alt="Pair-test Cross" width="500"/>
</div>



## 7. Validation Loss Evolution: GGN vs Deep4Net

<div align="center">
  <img src="figures/Learning Curves.png" alt="Validation Loss GGN vs Deep4Net" width="700"/>
</div>

**Interpretation:**  
The validation loss evolution curves on a succesful participant (98% acc) show that GGN achieves consistently lower validation loss compared to Deep4Net across epochs, suggesting better generalization and more stable learning. In contrast, Deep4Net quickly plateaus and shows signs of overfitting, as indicated by higher and stagnating validation loss values despite continued training.

---
