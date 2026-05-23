import google.generativeai as genai

genai.configure(api_key="YOUR_API_KEY")
model_ai = genai.GenerativeModel("models/text-bison-001")

def get_health_advice(data, prediction):

    if prediction == 1:
        status = "high risk of heart disease"
    else:
        status = "low risk of heart disease"

    prompt = f"""
    A patient has the following details: {data}.
    The model predicts that the patient has {status}.

    Provide:
    1. Simple explanation
    2. Diet advice
    3. Lifestyle recommendations
    """

    try:
        response = model_ai.generate_content(prompt)
        return response.text
    except:
        return "Maintain a healthy diet, exercise regularly, and consult a doctor."