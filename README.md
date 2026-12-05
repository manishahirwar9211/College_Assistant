# 🎓 College Assistant – AI-Powered RAG Chatbot

An AI-powered College Assistant built using **LangGraph, LangChain, Groq LLM, FAISS, and Streamlit**. It helps students get answers to academic and fee-related questions using official college PDF documents.

The application uses a **Conditional Retrieval-Augmented Generation (RAG)** workflow to classify student queries and route them to the appropriate knowledge source.

## 🚀 Features

- **Academic Query Assistance:** Answers questions about attendance, examinations, grading, credits, course structure, and degree requirements.
- **Fee Query Assistance:** Provides information about tuition fees, payment procedures, refunds, scholarships, and late charges.
- **General Query Handling:** Answers general questions directly using the Groq LLM without document retrieval.
- **Conditional RAG:** Automatically classifies queries and selects the appropriate retrieval path.
- **Programme-Based Responses:** Supports BCA, BBA, and B.Com (H) students.
- **Semantic Search:** Uses HuggingFace embeddings and FAISS for retrieving relevant document chunks.
- **Interactive Chat Interface:** Provides a Streamlit-based chatbot with conversation history.
- **PDF-Based Knowledge:** Uses separate academic handbook and fee structure documents.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | User interface |
| LangGraph | Workflow orchestration |
| LangChain | LLM and RAG integration |
| Groq | LLM inference |
| GPT-OSS-20B | Language model |
| HuggingFace | Text embeddings |
| Sentence Transformers | Embedding model |
| FAISS | Vector database |
| PyPDF | PDF document loading |
| RecursiveCharacterTextSplitter | Text chunking |

## 🏗️ Workflow Architecture

The application follows a conditional RAG architecture.

```text
                Student Query
                      |
                      v
              Classifier Node
                      |
              Conditional Router
                /     |     \
               /      |      \
              v       v       v
          Academic   Fee    General
            RAG      RAG    Response
             |        |        |
             v        v        |
        Academic   Fee PDF     |
         Handbook Retrieval   |
             |        |        |
             \        /        /
              \      /        /
               v    v        v
                Response Node
                      |
                      v
                 Final Answer
```

## 🔄 How It Works

1. **Query Classification:** The LLM classifies the student's query into academic, fee, or general.
2. **Conditional Routing:** LangGraph routes the query to the appropriate node.
3. **Document Retrieval:** Academic and fee queries retrieve relevant chunks from their respective PDF documents using FAISS.
4. **Context Generation:** Retrieved document chunks are combined into context.
5. **Response Generation:** Groq LLM generates a response based on the retrieved context or general knowledge.
6. **Streamlit Display:** The final response is displayed in the chatbot interface.

## 📂 Project Structure

```text
College-Assistant/
│
├── app.py
├── requirements.txt
├── academics_handbook.pdf
├── fee_structure.pdf
├── .env
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/College-Assistant.git
```

### 2. Navigate to the Project Directory

```bash
cd College-Assistant
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure API Key

Create a `.env` file in the project root directory:

```env
GROQ_API_KEY=your_groq_api_key
```

Get your API key from [Groq Console](https://console.groq.com/).

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🌐 Deployment

The application can be deployed using **Streamlit Community Cloud**.

1. Push your project to GitHub.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/).
3. Connect your GitHub repository.
4. Select `app.py` as the main file.
5. Add your Groq API key under App Settings → Secrets.

Add the following secret:

```toml
GROQ_API_KEY = "your_groq_api_key"
```

Ensure that the required PDF documents are available to the deployed application. Do not upload confidential documents or API keys to a public repository.

## 🧠 Key Concepts Implemented

- Retrieval-Augmented Generation (RAG)
- Conditional Routing in LangGraph
- StateGraph and State Management
- LLM-Based Query Classification
- Semantic Search and Vector Embeddings
- FAISS Vector Store
- Document Loading and Text Splitting
- Prompt Engineering
- Streamlit Chat Interface

## 🔮 Future Improvements

- Conversational memory for follow-up questions.
- PDF page references and source citations.
- Upload custom PDF documents through the interface.
- Support for additional academic programmes.
- Multilingual responses (English and Hindi).
- Improved retrieval using hybrid search and reranking.

## 👨‍💻 Author

**Manish Ahirwar**

B.Tech – Electrical & Electronics Engineering

Interested in Data Analytics, Machine Learning, Generative AI, and Agentic AI.

---

⭐ If you find this project useful, consider giving it a star!
