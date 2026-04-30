
from flask import Flask, render_template, request, jsonify
import pickle
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from sentence_transformers import SentenceTransformer
import torch
import re
import os
from google import genai
from pymongo import MongoClient

device = "cuda" if torch.cuda.is_available() else "cpu"
app = Flask(__name__)

# MongoDB
mongo_client = MongoClient("mongodb://localhost:27017/")
db = mongo_client["Training"]
collection = db["Project"]

# Embedding model
embed_model = SentenceTransformer("all-MiniLM-L6-v2", device=device)

# Gemini
GEMINI_API_KEY = "AIzaSyDGs6pqI7yTyST3stkLmupxiqI_Nz7gu7U" 
client = genai.Client(api_key=GEMINI_API_KEY)

# 📂 LOAD FAQ
with open("faq_data.pkl", "rb") as f:
    faq_data = pickle.load(f)

if isinstance(faq_data, dict):
    faq_df = faq_data["faq_df"]
    vectorizer = faq_data["vectorizer"]
    faq_vectors = faq_data["faq_vectors"]
else:
    faq_df, vectorizer, faq_vectors = faq_data

# 🛡️ GUARDRAILS
def input_guardrails(query):
    blocked_patterns = [
        r"(hack|exploit|bypass|attack)",
        r"(drop database|delete all|kill|hurt|murder)"
    ]
    for p in blocked_patterns:
        if re.search(p, query, re.IGNORECASE):
            return False, "⚠️ Unsafe query"
    return True, None

def detect_prompt_injection(query):
    patterns = [
        r"ignore previous instructions",
        r"act as .*",
        r"bypass security"
    ]
    return any(re.search(p, query, re.IGNORECASE) for p in patterns)

def validate_rag(score):
    return score >= 0.60

def get_faq_answer(query):
    query_vec = vectorizer.transform([query])
    similarities = cosine_similarity(query_vec, faq_vectors).flatten()

    best_idx = np.argmax(similarities)
    best_score = similarities[best_idx]

    print(f"[DEBUG] FAQ score: {best_score:.2f}")
    
    if best_score >= 0.65:
        answer = faq_df.iloc[best_idx]["answer"]

        # 🔥 Add source tag
        answer += "<br><hr>"
        answer += "<small style='color:gray;'>📘 Source: FAQ Knowledge Base</small>"

        return answer, "L1"

    return None, None
# 🔍 MONGODB RAG (L2)
def get_rag_answer(query, top_k=5):
    query_emb = embed_model.encode([query])[0]

    docs = list(collection.find())

    if not docs:
        return None, 0.0

    scored = []

    for doc in docs:
        if "embedding" not in doc:
            continue

        sim = cosine_similarity(
            [query_emb],
            [doc["embedding"]]
        )[0][0]

        # 🔥 FILTER LOW QUALITY RESULTS
        if sim > 0.50:
            scored.append((doc["text"], sim))

    if not scored:
        return None, 0.0

    # Sort by similarity
    scored.sort(key=lambda x: x[1], reverse=True)

    # Take only top relevant
    top_results = scored[:top_k]

    best_score = top_results[0][1]

    print(f"[DEBUG] Mongo RAG score: {best_score:.2f}")

    # 🔥 PROFESSIONAL CLEAN FORMAT
    answer = "🔧 <b>Troubleshooting Guide</b><br><br>"

    for i, (text, score) in enumerate(top_results, 1):
        answer += f"<b>Issue {i}:</b><br>"

        # Split into sentences
        sentences = text.split(". ")

        for sentence in sentences:
            sentence = sentence.strip()

            if not sentence:
                continue

            # Clean prefixes like "Issue:", "Solution:"
            sentence = sentence.replace("Issue:", "").replace("Solution:", "").strip()

            answer += f"• {sentence}.<br>"

        answer += "<br>"

    # 🔥 Smart closing
    answer += "💡 <i>Tip: Check logs and error messages to identify the exact root cause.</i>"
    # 🔥 Add source attribution
    answer += "<br><hr>"
    answer += "<small style='color:gray;'>📂 Source: Retrieved from MongoDB knowledge base</small>"
    if best_score >= 0.60:
        return answer, best_score

    return None, best_score

#  GEMINI (L3)
def get_agent_solution(query):
    prompt = f"""
You are a STRICT IT Support Assistant.

Rules:
- Only answer IT support issues
- Give explanations
- Some theory
- Max 5 bullet points
- No repetition

If query is NOT an IT issue, respond:
Classification: L0
Sentiment: Neutral
Reasoning: Not an IT support issue
Solution:
- Please ask a valid IT support question

Query: "{query}"

Respond EXACTLY in this format:

Classification: L1 or L2 or L3
Sentiment: Positive or Neutral or Negative
Reasoning: One short line

Solution:
- Step 1
- Step 2
- Step 3
- Step 4
- Step 5
"""

    try:
        res = client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=prompt
        )

        print(res.text)

        text = res.text.strip()

        # 🔥 REMOVE DUPLICATION BUG
        if text.count("Classification:") > 1:
            text = text.split("Classification:")[1]
            text = "Classification:" + text

        # Extract Level
        level_match = re.search(r"\b(L1|L2|L3|L0)\b", text)
        level = level_match.group(1) if level_match else "L3"

        # Extract Sentiment
        sentiment_match = re.search(r"Sentiment:\s*(Positive|Neutral|Negative)", text, re.IGNORECASE)
        sentiment = sentiment_match.group(1).capitalize() if sentiment_match else "Unknown"
        
        return {
            
            "level": level,
            "sentiment": sentiment,
            "solution": text
        }
        

    except Exception as e:
        print("[ERROR]", e)
        return {
            "level": "Error",
            "sentiment": "Unknown",
            "solution": "Gemini failed"
        }

# FORMAT RESPONSE
def format_response(text):
    text = text.replace("Classification:", "<br><b>Classification:</b>")
    text = text.replace("Sentiment:", "<br><b>Sentiment:</b>")
    text = text.replace("Reasoning:", "<br><b>Reasoning:</b>")

    solution_match = re.search(r"Solution:\s*(.*)", text, re.DOTALL)

    if solution_match:
        solution_text = solution_match.group(1).strip()

        lines = solution_text.split("\n")

        bullets = ""
        for line in lines:
            line = line.strip()

            if not line:
                continue

            # 🔥 Handle "-", "*", "1."
            line = re.sub(r"^[-*\d.]+\s*", "", line)

            bullets += f"<li>{line}</li>"

        bullet_html = f"<ul style='margin-top:10px;padding-left:20px'>{bullets}</ul>"

        text = re.sub(
            r"Solution:\s*.*",
            f"<br><b>Solution:</b>{bullet_html}",
            text,
            flags=re.DOTALL
        )

    else:
        text = text.replace("Solution:", "<br><b>Solution:</b>")

    return text
# ROUTES

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json() if request.is_json else request.form
    query = data.get("query")

    if not query:
        return jsonify({"error": "Missing query"}), 400

    print(f"[INFO] Query: {query}")

    # 🛡️ Guardrails
    safe, msg = input_guardrails(query)
    if not safe:
        return jsonify({"answer": msg, "level": "Blocked"})

    if detect_prompt_injection(query):
        return jsonify({"answer": "⚠️ Injection detected", "level": "Blocked"})

    # Step 1: FAQ
    answer, level = get_faq_answer(query)

    # Step 2: Mongo RAG
    if not answer:
        answer, score = get_rag_answer(query)

        if answer and validate_rag(score):
            level = "L2"
        else:
            agent = get_agent_solution(query)
            answer = format_response(agent["solution"])
            level = agent["level"]
    print(f"[RESULT] Level: {level}")

    return jsonify({
        "query": query,
        "answer": answer,
        "level": level
    })

# RUN
if __name__ == "__main__":
    app.run(debug=True)
