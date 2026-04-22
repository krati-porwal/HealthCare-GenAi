import streamlit as st
import os
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet

# ------------------ LOAD ENV ------------------
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

# Check API key
if not api_key:
    st.error("❌ GROQ_API_KEY not found. Please check your .env file")
    st.stop()

client = Groq(api_key=api_key)

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="Healthcare GenAI", layout="centered")

# ------------------ LOAD MODELS ------------------
@st.cache_resource
def load_models():
    return SentenceTransformer('all-MiniLM-L6-v2')

embed_model = load_models()

# ------------------ LOAD KNOWLEDGE BASE ------------------
@st.cache_data
def load_knowledge():
    with open("medical_knowledge.txt", "r") as f:
        docs = [line.strip() for line in f.readlines() if line.strip()]
    return docs

documents = load_knowledge()

# ------------------ CREATE FAISS INDEX ------------------
@st.cache_resource
def create_index(docs):
    embeddings = embed_model.encode(docs)
    dimension = embeddings.shape[1]
    idx = faiss.IndexFlatL2(dimension)
    idx.add(np.array(embeddings))
    return idx, embeddings

index, doc_embeddings = create_index(documents)

def create_pdf(text):
    pdf_path = "patient_summary.pdf"
    doc = SimpleDocTemplate(pdf_path)
    styles = getSampleStyleSheet()

    content = []
    for line in text.split("\n"):
        content.append(Paragraph(line, styles["Normal"]))

    doc.build(content)
    return pdf_path
# ------------------ UI ------------------
st.title("🏥 Healthcare Content Generator")
st.markdown("Generate professional patient summaries using AI + Vector DB")

topic = st.text_input("Enter Medical Topic (e.g., Diabetes Follow-up)")
patient_age = st.number_input("Patient Age", min_value=0, max_value=120, step=1)
gender = st.selectbox("Gender", ["Male", "Female", "Other"])

# ------------------ BUTTON ACTION ------------------
if st.button("Generate Summary"):

    if not topic:
        st.warning("⚠️ Please enter a medical topic")
        st.stop()

    st.write("🔄 Generating...")

    try:
        # -------- VECTOR SEARCH --------
        query_embedding = embed_model.encode([topic])
        D, I = index.search(np.array(query_embedding), k=2)

        context = "\n".join([documents[i] for i in I[0]])

        # -------- PROMPT --------
        prompt = f"""
        You are a professional medical assistant.If symptoms are not explicitly given, infer 2-3 common symptoms related to the topic.

        Use the following medical context:
        {context}

        Generate a structured Patient Summary using ONLY the provided information.
        Do NOT assume extra details.

        Input:
        - Topic: {topic}
        - Age: {patient_age}
        - Gender: {gender}

        Output format STRICTLY:

        1. Patient Information
        - Age:
        - Gender:

        2. Symptoms

        3. Diagnosis

        4. Treatment Plan

        5. Notes

        Keep it concise, professional, and medically accurate.
        """

        # -------- LLM CALL --------
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "user", "content": prompt}
            ]
        )

        output = response.choices[0].message.content

        # -------- DISPLAY --------
        st.success("✅ Generated Summary:")
        st.write(output)
        pdf_file = create_pdf(output)
        
        with open(pdf_file, "rb") as file:
            st.download_button(
                label="📄 Download as PDF",
                data=file,
                file_name="patient_summary.pdf",
                mime="application/pdf"
                )

    except Exception as e:
        st.error(f"❌ Error: {e}")