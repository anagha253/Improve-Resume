import os
from dotenv import load_dotenv
import chromadb
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import google.generativeai as genai


#load LLM key from .env file
load_dotenv()
LLM_KEY = os.getenv("LLM_KEY")

#initialize google generative ai
genai.configure(api_key=LLM_KEY)
model = genai.GenerativeModel("gemini-2.5-flash")


#chroma DB client
client = chromadb.PersistentClient(path= "./in_memory")
collection = client.get_or_create_collection(name="pdf_embeddings")


#load pfd file
def read_pdf(file):
    reader = PdfReader(file)
    return ' '.join([page.extract_text() for page in reader.pages])


#process pdf file and extract text
'''
1. After loading pdf, use langchain to chunk the data
2. Embedd the chunks using google generative ai embeddings
3. Store the embeddings in chromadb
'''

def chunk_pdf_text(text):
    text_splitter = RecursiveCharacterTextSplitter(
        separators = ["\n","\n\n", " ", ""],
        chunk_size = 1000,
        chunk_overlap = 200,
    )
    chunks = text_splitter.split_text(text)
    return chunks

def embedd_chunks(chunks):
    for i, chunk in enumerate(chunks):
        embedding = genai.embed_content(
            model="models/text-embedding-004",
            content = chunk,
            task_type="retrieval_document"
        )
        #store in chromadb
        collection.add(
        ids=[str(i)],
        embeddings=[embedding['embedding']],
        documents=[chunk]
    )
        

#format output

def process_pdf(file):
    text = read_pdf(file)
    chunks = chunk_pdf_text(text)
    embedd_chunks(chunks)
    print(f"Processed {len(chunks)} chunks from the PDF.")

    query = "Summarize the resume in a few lines with respect to skills"
    query_embed = genai.embed_content(
    model="models/text-embedding-004",
    content=query,
    task_type="retrieval_query"
    )['embedding']
    result = collection.query(
        query_embeddings = [query_embed],
        n_results = 1
    )['documents'][0][0]


    #ask LLM a question about the PDF
    rag_query = '''You are a Professional Resume Analyser,
    From the resume = {result}, list the top 5 technical skills 
    in numbered list and what roles in 2026 should the user apply for? 
    Provide your answer in less than 100 words.'''

    response = model.generate_content(
        rag_query
    )
    print(f"Response from LLM: {response.text}")


if __name__ == "__main__":
    pdf_file = "resume.pdf"
    process_pdf(pdf_file)

