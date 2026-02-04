# 📄 Smart Resume Analyzer (RAG Pipeline)

A Python-based **Retrieval-Augmented Generation (RAG)** tool that ingests PDF resumes, creates vector embeddings, and uses Google's Gemini 2.5 Flash to analyze technical skills and suggest career roles.

## 🚀 Features

* **PDF Ingestion:** Extracts raw text from PDF files using `PyPDF2`.
* **Intelligent Chunking:** Uses `LangChain` to split text into manageable context windows with overlap logic.
* **Vector Storage:** Implements `ChromaDB` (Persistent) to store and retrieve document embeddings locally.
* **Advanced Embeddings:** Utilizes Google's `text-embedding-004` model optimized for retrieval tasks.
* **AI Analysis:** Powered by **Gemini 2.5 Flash** to generate concise, actionable career insights.

## 🛠️ Tech Stack

* **Language:** Python 3.10+
* **LLM:** Google Gemini 2.5 Flash
* **Vector DB:** ChromaDB
* **Orchestration:** LangChain (Text Splitters)
* **Utilities:** PyPDF2, python-dotenv

## ⚙️ Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/anagha253/Improve-Resume.git
cd Improve-Resume