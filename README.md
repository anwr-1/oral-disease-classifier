# 🦷 Oral Diseases Image Classification

![Python](https://img.shields.io/badge/Python-3.12-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange) ![Streamlit](https://img.shields.io/badge/Streamlit-app-red) ![Kaggle](https://img.shields.io/badge/Kaggle-notebook-20BEFF)

Classifies photos of teeth/gums into six oral disease categories. Compares a
custom CNN against fine-tuned EfficientNetB0 and ResNet50 models, and deploys
the best one as a Streamlit app.

**Classes:** Calculus · Caries · Gingivitis · Hypodontia · Mouth Ulcer · Tooth Discoloration

## 🔗 Links

- **Training notebook (Kaggle):** [oral-disease-detector](https://www.kaggle.com/code/anwernasr/oral-disease-detector)
- **Trained model (EfficientNetB0):** [download](https://www.kaggle.com/code/anwernasr/oral-disease-detector/output?scriptVersionId=339069317&select=best_pretrained_EfficientNetB0_model.h5)

## Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Custom CNN | 0.7578 | 0.7602 | 0.7578 | 0.7518 |
| **EfficientNetB0** | **0.8251** | **0.8330** | **0.8251** | **0.8251** |
| ResNet50 | 0.7318 | 0.7513 | 0.7318 | 0.7259 |

EfficientNetB0 performed best and is the model used in the deployed app.

> Note: the dataset is imbalanced (183–2349 images per class), and the model
> has no "healthy" class — it always predicts the closest matching disease, so
> the app flags low-confidence predictions instead of stating them as fact.

## Running the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

Download the trained model from the link above and place it in the same
folder as `app.py` before running.

## Project structure

```
oral-disease-classifier/
├── app.py
├── requirements.txt
└── README.md
```

## License

MIT
