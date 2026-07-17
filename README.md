# GenAI Log Analyzer System

An end-to-end **Generative AI-powered Log Analysis Platform** that leverages **Retrieval-Augmented Generation (RAG)** for intelligent log analysis, semantic search, and anomaly detection. The system combines **FastAPI**, **FAISS**, **HuggingFace Transformers**, **PyTorch**, and **Streamlit** to provide real-time log intelligence.

---

## Features

- Intelligent log analysis using Retrieval-Augmented Generation (RAG)
- Semantic search over logs using FAISS vector database
- REST APIs built with FastAPI
- Real-time log ingestion through Streamlit
- Rule-based anomaly detection combined with LLM summarization
- Efficient embedding generation using HuggingFace models
- LoRA-based fine-tuning using HuggingFace PEFT
- Docker support for containerized deployment

---

## Tech Stack

| Category | Technology |
|----------|------------|
| Language | Python |
| Backend | FastAPI |
| Frontend | Streamlit |
| Vector Database | FAISS |
| LLM Framework | HuggingFace Transformers |
| Fine-Tuning | HuggingFace PEFT (LoRA) |
| Deep Learning | PyTorch |
| Containerization | Docker |

---

## Project Structure

```text
GenAI-RAG-Log-Analyzer/
│
├── api.py
├── app.py
├── build_index.py
├── requirements.txt
├── Dockerfile
├── README.md
├── logs.txt
└── faiss_index/
    ├── index.faiss
    └── index.pkl
```

---

## Installation

### Clone the Repository

```bash
git clone https://github.com/Ashya-Joselin/GenAI-RAG-Log-Analyzer.git
cd GenAI-RAG-Log-Analyzer
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Build the Vector Index

Generate the FAISS index:

```bash
python build_index.py
```

This creates:

```
faiss_index/
├── index.faiss
└── index.pkl
```

---

## Run the FastAPI Backend

```bash
uvicorn api:app --reload
```

Backend URL:

```
http://127.0.0.1:8000
```

FastAPI Docs:

```
http://127.0.0.1:8000/docs
```

---

## Run the Streamlit Frontend

```bash
streamlit run app.py
```

---

## Docker

Build the Docker image:

```bash
docker build -t genai-log-analyzer .
```

Run the container:

```bash
docker run -p 8000:8000 genai-log-analyzer
```

---

## Workflow

```text
Log Files
      │
      ▼
Embedding Generation
(HuggingFace Transformers)
      │
      ▼
FAISS Vector Index
      │
      ▼
Semantic Retrieval
      │
      ▼
Retrieval-Augmented Generation (RAG)
      │
      ▼
LLM Analysis & Summarization
      │
      ▼
Streamlit Dashboard
```

---

## Technologies Used

- Python
- FastAPI
- Streamlit
- FAISS
- HuggingFace Transformers
- HuggingFace PEFT (LoRA)
- PyTorch
- Docker

---

## Future Enhancements

- Multi-format log support
- Kubernetes log monitoring
- Cloud deployment (AWS/Azure/GCP)
- Authentication & Role-Based Access
- Real-time streaming using Kafka
- Grafana dashboard integration
- Multi-LLM support

---

## Author

**Ashya J**

B.Tech Computer Science Engineering (AI & Robotics)

Skills:
- Artificial Intelligence
- Machine Learning
- Data Science
- Python
- Java
- SQL
- AWS

---

## License

This project is licensed under the MIT License.
