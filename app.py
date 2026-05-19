import gradio as gr
import numpy as np

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from sklearn.metrics.pairwise import cosine_similarity


model=SentenceTransformer(
    "all-MiniLM-L6-v2"
)

def extract_resume_text(pdf_file):

    reader=PdfReader(pdf_file.name)

    text=""

    for page in reader.pages:
        extracted=page.extract_text()
        if extracted:
            text+=extracted
    
    return text


def analyze_resume(pdf_file,job_description):
    resume_text=extract_resume_text(pdf_file)

    resume_embedding=model.encode([resume_text])

    job_embedding=model.encode([job_description])

    similarity=cosine_similarity(resume_embedding,job_embedding)[0][0]

    score=round(similarity*100,2)

    skills = [
        "Python",
        "Machine Learning",
        "Deep Learning",
        "TensorFlow",
        "PyTorch",
        "SQL",
        "Data Analysis",
        "NLP",
        "Docker",
        "Git",
        "Java",
        "C++"
    ]

    found_skills=[]
    missing_skills=[]

    resume_lower=resume_text.lower()

    for skill in skills:

        if skill.lower().strip() in resume_lower.strip():
            found_skills.append(skill)

        else:
            missing_skills.append(skill)

    result=f"""
Resume Match Score: {score:.2f} %

Strong Skills:
{', '.join(found_skills)}

Missing Skills:
{', '.join(missing_skills)}
"""

    return result

demo = gr.Interface(
    fn=analyze_resume,

    inputs=[
        gr.File(label="Upload Resume PDF"),

        gr.Textbox(
            lines=8,
            label="Paste Job Description"
        )
    ],

    outputs="text",

    title="AI Resume Analyzer",

    description="Upload resume and compare with job description"
)


# -----------------------------
# LAUNCH APP
# -----------------------------

demo.launch()