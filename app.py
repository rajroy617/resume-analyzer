import streamlit as st
import pdfplumber
import docx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("Resume Analyzer")

resume = st.file_uploader("Upload your resume", type=["pdf", "docx"])
jd = st.text_area("Paste your job description here", height=200)

if st.button("Analyze Resume"):
    if resume and jd:
        text = ""
        if resume.name.endswith(".pdf"):
            with pdfplumber.open(resume) as pdf:
                for page in pdf.pages:
                    text += page.extract_text() or ""
        else:
            doc = docx.Document(resume)
            for para in doc.paragraphs:
                text += para.text + " "
                    
        vec = TfidfVectorizer(stop_words='english')
        tfidf = vec.fit_transform([text, jd])
        score = cosine_similarity(tfidf[0], tfidf[1])[0][0]
        st.metric("Resume Match Score", f"{score * 100:.0f}%")

        skills = ["python", "java", "javascript", "html", "css", "sql", "react", "node", "django", "flask", "machine learning", "git", "aws"]
        resume_text = text.lower()
        jd_text = jd.lower()
        needed = [s for s in skills if s in jd_text]
        have = [s for s in needed if s in resume_text]
        missing = [s for s in needed if s not in resume_text]
        st.write("Matched Skills:", ", ".join(have))
        st.write("Missing Skills:", ", ".join(missing))

        if missing:
            st.subheader("Suggestions to Improve Your Resume")
            for s in missing:
                st.write(f"Add {s} to your resume to better match the job description.")
        else:
            st.success("Your resume matches all the required skills in the job description!")

        if score < 0.3:
            st.warning("Your resume has a low match score with the job description. Consider improving it.")
    else:
        st.warning("Please upload a resume and paste a job description to analyze.")