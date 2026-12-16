# Pneumonia Detection from Chest X-Rays
ResNet18 (PyTorch), tuned with Optuna, tracked with MLflow.

Data: Chest X-Ray Images (Pneumonia), Kaggle (paultimothymooney/chest-xray-pneumonia).

## Train
Open `pneumonia_training.ipynb` in Google Colab, select a T4 GPU, Run all.

## Run the app
Put `model.pth` next to `app.py`, then:

    pip install -r requirements.txt
    streamlit run app.py

## Results
Add your test metrics, confusion matrix and MLflow screenshots here.

Educational use only. Not for medical diagnosis.
Final results (accuracy 91.7%, recall 99.2%, F1 93.7%).
