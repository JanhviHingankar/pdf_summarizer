import streamlit as st
from PyPDF2 import PdfReader
from transformers import pipeline
import re

st.set_page_config(page_title="PDF Summarizer", layout="wide")
st.title("📄PDF Summarizer ")

# Step 1: Extract and clean text from PDFs
def extract_text_from_pdfs(pdf_files):
    text = ""
    for pdf in pdf_files:
        reader = PdfReader(pdf)
        for page in reader.pages:
            content = page.extract_text()
            if content:
                text += content + "\n"
    return clean_text(text)

# Step 2: Clean up formatting issues
def clean_text(text):
    text = re.sub(r'\s+', ' ', text)  # Collapse multiple spaces and line breaks
    text = text.replace(' -', '-')    # Fix hyphen spacing
    return text.strip()

# Step 3: Load local summarization model
@st.cache_resource
def load_summarizer():
    return pipeline("summarization", model="facebook/bart-large-cnn")

summarizer = load_summarizer()

# Step 4: Upload and summarize PDFs
pdf_files = st.file_uploader("Upload one or more PDF files", type="pdf", accept_multiple_files=True)

if pdf_files and st.button("Summarize PDFs"):
    with st.spinner("Extracting and cleaning text..."):
        full_text = extract_text_from_pdfs(pdf_files)

    with st.spinner("Generating summary..."):
        chunks = [full_text[i:i+1000] for i in range(0, len(full_text), 1000)]
        summaries = summarizer(chunks, max_length=150, min_length=40, do_sample=False)
        final_summary = " ".join([s['summary_text'] for s in summaries])
        st.subheader("📝 Summary:")
        st.write(final_summary)
