import streamlit as st
import pandas as pd
import PyPDF2
import spacy
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import io

nlp = spacy.load('en_core_web_sm')

st.set_page_config(page_title="AI Resume Screening", page_icon="📄", layout="wide")
st.title("📄 AI Resume Screening System")
st.markdown("ارفعي وصف الوظيفة وملفات الـ CVs وهيرتّبهم تلقائياً!")

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_skills(text):
    doc = nlp(text)
    skills = [token.text.lower() for token in doc if not token.is_stop and not token.is_punct and token.is_alpha]
    return ' '.join(skills)

def read_pdf(file):
    text = ""
    reader = PyPDF2.PdfReader(file)
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

def match_cv_to_job(cv_text, job_description):
    cv_cleaned = extract_skills(clean_text(cv_text))
    job_cleaned = extract_skills(clean_text(job_description))
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([cv_cleaned, job_cleaned])
    similarity = cosine_similarity(vectors[0], vectors[1])[0][0]
    return round(similarity * 100, 2)

# Job Description
st.subheader("📝 وصف الوظيفة")
job_desc = st.text_area("اكتبي وصف الوظيفة هنا", height=150, placeholder="We are looking for a Data Scientist with Python, ML, SQL...")

# Upload CVs
st.subheader("📂 ارفعي ملفات الـ CVs")
uploaded_cvs = st.file_uploader("ارفعي ملفات PDF", type="pdf", accept_multiple_files=True)

if st.button("🔍 ابدأي الفرز") and job_desc and uploaded_cvs:
    results = []
    with st.spinner("بيحلل الـ CVs..."):
        for cv_file in uploaded_cvs:
            cv_text = read_pdf(cv_file)
            score = match_cv_to_job(cv_text, job_desc)
            status = "✅ مناسب" if score >= 50 else "❌ غير مناسب"
            results.append({
                'المتقدم': cv_file.name.replace('.pdf', ''),
                'نسبة الملاءمة %': score,
                'الحالة': status
            })

    df = pd.DataFrame(results).sort_values('نسبة الملاءمة %', ascending=False).reset_index(drop=True)

    st.subheader("📊 النتايج")
    col1, col2, col3 = st.columns(3)
    col1.metric("إجمالي المتقدمين", len(df))
    col2.metric("مناسبين", len(df[df['الحالة'] == '✅ مناسب']))
    col3.metric("غير مناسبين", len(df[df['الحالة'] == '❌ غير مناسب']))

    st.dataframe(df, use_container_width=True)

    # Download
    csv = df.to_csv(index=False).encode('utf-8-sig')
    st.download_button("📥 تحميل النتايج CSV", csv, "results.csv", "text/csv")

else:
    if not job_desc and not uploaded_cvs:
        st.info("👆 اكتبي وصف الوظيفة وارفعي الـ CVs ابدأي")
