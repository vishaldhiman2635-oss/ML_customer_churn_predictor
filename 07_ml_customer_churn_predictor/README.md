# TelcoGuard — Customer Churn Prediction Pipeline

An intermediate end-to-end Machine Learning pipeline for telecom customer churn prediction using `scikit-learn` (`ColumnTransformer`, `Pipeline`), cross-model benchmarking (`LogisticRegression`, `RandomForestClassifier`, `GradientBoostingClassifier`), ROC-AUC & F1 evaluation, and a FastAPI inference service.

## Quickstart
```bash
pip install -r requirements.txt
python src/generate_data.py
python src/train.py
uvicorn src.api:app --reload
```
