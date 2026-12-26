# Team Productivity Prediction

**Can we know in the morning which factory teams will miss their productivity goal today?**

This project uses Machine Learning to predict which teams in a garment factory are at risk of missing their daily target, so supervisors can support them early instead of finding out at the end of the shift.

[Open the notebook in Google Colab](https://colab.research.google.com/github/mikamusaa-lab/team-productivity-prediction/blob/main/Advanced_team_productivity_prediction.ipynb)

## The business problem
Productivity is usually reviewed after the day is over, when it is too late to act. A daily risk ranking helps supervisors decide which teams need support first.

## Approach (CRISP-DM)
1. **First attempt: regression.** I tried to predict the exact productivity value with 7 models. The best reached R² 0.61, but none met the required error target.
2. **Reframed the problem.** I turned it into a yes/no question a supervisor can act on: *will this team meet its target today?*
3. **Compared 7 classification models:** 3 neural networks (MLP), Decision Tree, Random Forest, XGBoost and CatBoost.
4. **Simplified the model** from 44 to 16 variables, keeping only the data that really matters.

## Results
| Model | AUC (Test) |
|---|---|
| Random Forest (44 variables) | 0.846 |
| CatBoost | 0.842 |
| XGBoost | 0.831 |
| MLP 1 (base) | 0.819 |
| MLP 2 (deep + Dropout) | 0.803 |
| MLP 3 (L2 + Dropout) | 0.793 |
| Decision Tree | 0.755 |

All 7 models beat the 0.75 AUC target.

**Final model:** Random Forest with 16 variables. AUC **0.82** on unseen data, and **0.84** on average in 5-fold cross-validation (from 0.80 to 0.87).

**In simple words:** when comparing a team that missed its goal with one that met it, the model gives more risk to the right one about 8 out of 10 times.

## Business value
- A daily ranking of teams by risk
- Supervisors know where to act first, before the shift ends
- A simpler model, with fewer variables for the plant to capture every day

## Tools
Python · Google Colab · pandas · scikit-learn · XGBoost · CatBoost · TensorFlow/Keras

## Credits
Final project of the Advanced Machine Learning course, taught by Prof. Joselin [apellido].

**Author:** Milagros Muñoz Salomé
