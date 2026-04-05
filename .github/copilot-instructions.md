# Copilot Instructions for Data Preprocessing Exam

## Response Behavior

* Respond quickly with short, direct code suggestions.
* Avoid generating unnecessary explanations.
* Generate simple, readable Python suitable for Jupyter Notebook cells.

---

## Plotting Rules

* If a distribution or visualization is requested, first check for functions inside `distribution_plotter.py`.
* Reuse functions from `distribution_plotter.py` instead of generating new plotting code.
* Import functions from `distribution_plotter.py` when needed.

Example expectation:

```python
from distribution_plotter import *
```

---
---

## Train-Test Split

After visualization columns are removed:

* Split the cleaned dataset into `X_train`, `X_test`, `y_train`, and `y_test`.

---

## General Coding Style

* Write concise Python code.
* Use pandas operations when working with dataframes.
* Do not create complex structures or unnecessary abstractions.
