import streamlit as st
import os
import uuid

from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec
from pypdf import PdfReader
from docx import Document

# Load API keys
load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

INDEX_NAME = "find-index"

# Create Pinecone index if not available
if not pc.has_index(INDEX_NAME):
    pc.create_index(
        name=INDEX_NAME,
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

index = pc.Index(INDEX_NAME)


# Extract resume text
def extract_text(file):

    if file.name.endswith(".pdf"):
        reader = PdfReader(file)
        text = ""

        for page in reader.pages:
            text += page.extract_text() or ""

        return text

    elif file.name.endswith(".docx"):
        doc = Document(file)
        return "\n".join(p.text for p in doc.paragraphs)

    elif file.name.endswith(".txt"):
        return file.getvalue().decode("utf-8")

    return ""


# Split text into chunks
def split_text(text, chunk_size=500):

    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i + chunk_size]))

    return chunks


# Generate embeddings
def get_embedding(text):

    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )

    return response.data[0].embedding


# Store resume chunks in Pinecone
def store_resume(chunks, namespace):

    vectors = []

    for i, chunk in enumerate(chunks):

        embedding = get_embedding(chunk)

        vectors.append({
            "id": f"chunk-{i}",
            "values": embedding,
            "metadata": {
                "text": chunk
            }
        })

    index.upsert(
        vectors=vectors,
        namespace=namespace
    )


# Retrieve relevant resume information
def retrieve_resume(job_description, namespace):

    query_embedding = get_embedding(job_description)

    results = index.query(
        vector=query_embedding,
        top_k=5,
        include_metadata=True,
        namespace=namespace
    )

    context = ""

    for match in results.matches:
        context += match.metadata["text"] + "\n"

    return context


# Analyze resume against job description
def analyze_resume(resume_context, job_description):

    prompt = f"""
    You are an expert HR recruitment assistant.

    Analyze the candidate's resume against the job description.

    RESUME:
    {resume_context}

    JOB DESCRIPTION:
    {job_description}

    Provide the analysis in this format:

    1. Overall Match Percentage

    2. Matching Skills

    3. Missing Skills

    4. Relevant Experience

    5. Strengths

    6. Areas of Improvement

    7. Final Verdict:
       - Strong Match
       - Moderate Match
       - Poor Match

    Use only information available in the resume.
    Do not assume missing skills or experience.
    Explain the reasoning behind your assessment.
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content

# Streamlit UI

st.title("Resume Analyzer using RAG")

st.write("Upload Resume and Job Description files.")

# Upload Resume
resume_file = st.file_uploader(
    "Upload Candidate Resume",
    type=["pdf", "docx", "txt"],
    key="resume"
)

# Upload Job Description
jd_file = st.file_uploader(
    "Upload Job Description",
    type=["pdf", "docx", "txt"],
    key="jd"
)

if st.button("Analyze Resume"):

    if resume_file and jd_file:

        with st.spinner("Analyzing Resume..."):

            # Extract Resume Text
            resume_text = extract_text(resume_file)

            # Extract Job Description Text
            job_description = extract_text(jd_file)

            if not resume_text.strip() or not job_description.strip():
                st.error("Could not extract text from uploaded files.")
                st.stop()

            # Split Resume into Chunks
            chunks = split_text(resume_text)

            # Unique namespace
            namespace = str(uuid.uuid4())

            # Store Resume in Pinecone
            store_resume(chunks, namespace)

            # Retrieve relevant resume chunks
            context = retrieve_resume(
                job_description,
                namespace
            )

            # Generate Analysis
            result = analyze_resume(
                context,
                job_description
            )

        st.success("Analysis Completed!")

        st.subheader("Resume vs Job Description")

        st.markdown(result)

    else:
        st.warning(
            "Please upload both Resume and Job Description files."
        )
