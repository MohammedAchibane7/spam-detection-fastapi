# Spam Detection (TF-IDF + Logistic Regression) + FastAPI Demo

## Project
Spam vs Ham SMS classification using TF-IDF and Logistic Regression.
Includes:
- Training notebook
- Saved pipeline
- FastAPI endpoint `/predict`
- Simple HTML demo page

## Structure
- `projet1.ipynb`: training + evaluation
- `model/`: saved pipeline (joblib)
- `spam_app/`: FastAPI app + `index.html`

## Run (Windows)
1) Install requirements:
```bash
pip install fastapi uvicorn scikit-learn joblib
