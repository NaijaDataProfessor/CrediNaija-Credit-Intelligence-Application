# CrediNaija Credit Intelligence — Streamlit App

## Files
- `app.py` — polished Streamlit front end.
- `requirements.txt` — Python dependencies.
- `models/credinaija_lr_pipeline.joblib` — fitted model artifact to be exported from Databricks.

## 1. Export the trained model from Databricks

Your uploaded notebook trains and saves `lr_pipeline`. Run this in Databricks after the pipeline has been fitted:

```python
import joblib

# Save to a location you can download from Databricks
joblib.dump(lr_pipeline, "/dbfs/FileStore/credinaija_lr_pipeline.joblib")
```

Then download the artifact from your Databricks workspace/FileStore and put it in this project at:

```text
models/credinaija_lr_pipeline.joblib
```

The app deliberately uses the Logistic Regression pipeline because that is the model exported in the uploaded notebook. The notebook also fits a Random Forest model, but the saved artifact shown there is Logistic Regression.

## 2. Local setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## 3. Deploy

Push `app.py`, `requirements.txt`, and the `models/` folder containing the Joblib file to your deployment repository. On Streamlit Community Cloud, set the main file path to `app.py`.

For a private or commercial deployment, store the model in a controlled artifact store or secure deployment secret/storage mechanism rather than committing a sensitive model artifact to a public repository.

## Model and risk limitations

- The notebook target is `creditworthy` (1 = creditworthy, 0 = not creditworthy).
- The notebook applies RandomUnderSampler to the training data only.
- Because the fitted model is trained on resampled data, raw `predict_proba` outputs may not represent calibrated real-world default or repayment probabilities.
- The displayed 300–850 score is an illustrative transformation of the model's class-1 probability, not a bureau score or regulatory standard.
- The source dataset is synthetic. Do not use this application for live loan approval, pricing or rejection without representative real-world validation, calibration, fairness testing, governance and security controls.
