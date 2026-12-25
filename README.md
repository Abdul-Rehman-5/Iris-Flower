# Iris flower classification

Tells three species of iris apart from four measurements of the flower. It uses logistic regression and has a web app with sliders.

## Results

It classified all 30 held-out flowers correctly. That is common for this dataset: it is small, and the species are easy to separate.

## Run it

```bash
git clone https://github.com/Abdul-Rehman-5/Iris-Flower.git
cd Iris-Flower
pip install -r requirements.txt
streamlit run app.py
```

To train it again, run `python Iris.py`.

## Files

| File | What it is |
|---|---|
| `app.py` | The Streamlit app |
| `Iris.py` | Trains the model and saves it |
| `iris.csv` | The Iris dataset, with 150 flowers |
| `model.pkl, scaler.pkl, encoder.pkl` | The trained model, its scaler and its label encoder |

## Limitations

This is a small learning project, and 30 test flowers are too few to prove how it would do on new ones.
