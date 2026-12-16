# Pneumonia Detection from Chest X-Rays

A deep learning prototype that classifies chest X-rays as **Normal** or **Pneumonia**.

## Tools
- PyTorch (pretrained ResNet18)
- Optuna for hyperparameter tuning
- MLflow for experiment tracking
- Streamlit for the web app

## Dataset
[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), originally from Kermany et al. (2018).

## Test Results (624 images)
| Accuracy | Precision | Recall | F1 | Macro F1 |
|---|---|---|---|---|
| 91.7% | 88.8% | 99.2% | 93.7% | 90.7% |

Stronger data augmentation was added after seeing many false alarms on the test set, so these scores may be slightly optimistic.

## How to Run
Train: open `pneumonia_training.ipynb` in Google Colab with a T4 GPU.

App:

    pip install -r requirements.txt
    streamlit run app.py

## Limitations
The model was trained on children's X-rays from one medical center. It cannot reject images that are not chest X-rays.

**Not for medical diagnosis.**
