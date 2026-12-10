import json
from pathlib import Path
import pandas as pd
import spacy
from transformers import pipeline

DATA_FILE = Path("quizzes.json")


def load_quizzes(filepath: Path = DATA_FILE) -> dict:
    if filepath.exists():
        with filepath.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {"quizzes": []}


def save_quizzes(data: dict, filepath: Path = DATA_FILE) -> None:
    with filepath.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def extract_sentences(text: str) -> list[str]:
    try:
        nlp = spacy.load("en_core_web_sm")
        doc = nlp(text)
        return [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    except OSError:
        # Fallback if en_core_web_sm hasn't been downloaded yet
        return [s.strip() for s in text.split(".") if s.strip()]


def generate_questions_from_text(text: str, topic: str = "General") -> list[dict]:
    sentences = extract_sentences(text)
    # Example using a Hugging Face Transformers model (e.g., T5 / question generation)
    qg = pipeline("text2text-generation", model="valhalla/t5-small-qg-hl")

    questions = []
    for sent in sentences[:3]:
        prompt = f"generate question: {sent}"
        result = qg(prompt, max_new_tokens=64)[0]["generated_text"]
        questions.append({
            "topic": topic,
            "context": sent,
            "question": result,
        })
    return questions


def quizzes_to_dataframe(data: dict) -> pd.DataFrame:
    rows = []
    for quiz in data.get("quizzes", []):
        topic = quiz.get("topic", "General")
        for q in quiz.get("questions", []):
            rows.append({
                "quiz_id": quiz.get("id"),
                "topic": topic,
                "question": q.get("question"),
                "answer": q.get("answer", ""),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    quiz_data = load_quizzes()
    df = quizzes_to_dataframe(quiz_data)
    print("Loaded quizzes as Pandas DataFrame:")
    print(df)

    # Uncomment below once transformers & torch are installed to generate new questions:
    # sample_text = "Python is widely used for data science and natural language processing. spaCy helps extract linguistic features."
    # new_qs = generate_questions_from_text(sample_text, topic="Python & NLP")
    # print(new_qs)

