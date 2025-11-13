from openai import OpenAI

def llm_generate_advice(symptoms, age, history, top_conditions):
    prompt = f"""
    You are a medical-advice assistant (non-diagnostic). User: age {age}, symptoms: {', '.join(symptoms)}.
    Top suspected conditions: {', '.join(top_conditions)}.
    Provide:
    1) Short likely causes (2-3 lines each, with confidence).
    2) Practical immediate home steps.
    3) When to see a doctor (red flags).
    Keep it concise and safe.
    """
    # call OpenAI or local LLM here, ensure you apply a safety wrapper
