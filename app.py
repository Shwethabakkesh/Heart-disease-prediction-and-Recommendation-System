import gradio as gr
import pandas as pd
from model import predict_heart
from utils import get_health_advice

def predict_system(age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal):

    data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

    prediction = predict_heart(data)
    advice = get_health_advice(data, prediction)

    if prediction == 1:
        result = "⚠️ High Risk of Heart Disease"
    else:
        result = "✅ Low Risk of Heart Disease"

    return result, advice


interface = gr.Interface(
    fn=predict_system,
    inputs=[gr.Number(label="Age"),
            gr.Number(label="Sex"),
            gr.Number(label="CP"),
            gr.Number(label="BP"),
            gr.Number(label="Chol"),
            gr.Number(label="FBS"),
            gr.Number(label="ECG"),
            gr.Number(label="HR"),
            gr.Number(label="Exang"),
            gr.Number(label="Oldpeak"),
            gr.Number(label="Slope"),
            gr.Number(label="CA"),
            gr.Number(label="Thal")],
    outputs=["text", "text"],
    title="AI Heart Disease Prediction System"
)

interface.launch()