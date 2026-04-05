# Heart Disease Prediction

End-to-end notebook pipeline for predicting whether a person has a history of heart disease or attack.

The project is built around a single notebook, [`heart_disease_prediction_pipeline.ipynb`](./heart_disease_prediction_pipeline.ipynb), which:

- loads the train and test CSV files
- handles missing values
- engineers `BMI Bucket`, `Age Group`, and a compact risk-count feature
- encodes categorical features and normalizes numeric features
- trains Logistic Regression and LightGBM
- tunes the decision threshold for **F2-score**
- exports a `submission.csv` file

## Project Structure

```text
.
|-- heart_disease_prediction_pipeline.ipynb
|-- README.md
|-- requirements.txt
```

Dataset and generated artifacts are intentionally excluded from version control.

## Dataset Files Needed Locally

Place the following files in the project root before running the notebook:

- `train.csv`
- `test.csv`
- `sample_submission.csv`

These files are **not** committed to the repository.

## Environment Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## How To Run

1. Make sure the dataset files are present in the project root.
2. Open `heart_disease_prediction_pipeline.ipynb` in Jupyter Notebook or VS Code.
3. Run all cells from top to bottom.
4. The notebook will generate:
   - `submission.csv`
   - `model_comparison.csv`

## Modeling Approach

The notebook trains two models with the same preprocessing backbone:

- **Logistic Regression**
- **LightGBM**

It then compares:

- Logistic Regression alone
- LightGBM alone
- a simple 50/50 blend of both models

The final prediction threshold is tuned against out-of-fold probabilities using **F2-score**, which prioritizes recall more than F1.

## Best Cross-Validated Result

| Model | Best Threshold | Best F2 |
|---|---:|---:|
| Blend (LR + LightGBM) | 0.50 | 0.54106 |
| LightGBM | 0.50 | 0.53936 |
| Logistic Regression | 0.50 | 0.53824 |

## Notes

- The training data contains a small number of rows with missing target labels; those rows are dropped before modeling.
- The dataset is imbalanced, so both models use class-imbalance handling.
- The notebook was written to run end-to-end from a clean project folder as long as the required CSV files are present.

## Output

After a successful run, the notebook writes:

- `submission.csv` for competition upload
- `model_comparison.csv` with the cross-validated F2 summary

