import os
import streamlit as st

from typing import TypedDict, Annotated
from dotenv import load_dotenv

from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END

from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="College Assistant",
    page_icon="🎓",
    layout="wide"
)

load_dotenv()

st.title("🎓 College Assistant")
st.caption("Your AI-powered assistant for academic rules, fees and college-related queries.")


# ==========================================
# 2. API KEY
# ==========================================

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    try:
        groq_api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        st.error("GROQ_API_KEY not found. Please add it to your .env file.")
        st.stop()


# ==========================================
# 3. EMBEDDINGS AND RETRIEVERS
# ==========================================

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


@st.cache_resource
def build_retriever(pdf_path):

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(documents)

    embeddings = load_embeddings()

    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    return vectorstore.as_retriever(
        search_kwargs={"k": 4}
    )


# ==========================================
# 4. LOAD PDF RETRIEVERS
# ==========================================

@st.cache_resource
def load_retrievers():

    academic_retriever = build_retriever(
        "academics_handbook.pdf"
    )

    fee_retriever = build_retriever(
        "fee_structure.pdf"
    )

    return academic_retriever, fee_retriever


try:
    with st.spinner("Loading college documents..."):
        academic_retriever, fee_retriever = load_retrievers()

except Exception as e:
    st.error(f"Error loading PDF documents: {e}")
    st.stop()


# ==========================================
# 5. LLM
# ==========================================

@st.cache_resource
def load_llm():

    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.4,
        api_key=groq_api_key
    )


llm = load_llm()


# ==========================================
# 6. LANGGRAPH STATE
# ==========================================

class State(TypedDict):

    programme: str
    messages: Annotated[list, add_messages]
    query_type: str
    retrieved_context: str


# ==========================================
# 7. CLASSIFIER NODE
# ==========================================

def classifier_node(state: State) -> dict:

    last_message = state["messages"][-1].content

    prompt = f"""
    Classify the following student query into exactly one category:
    academic, fee, or general.

    Academic:
    Attendance, exams, grading, credits, promotion,
    course structure, summer training, degree requirements.

    Fee:
    Tuition, payment, refund, late charges, scholarships,
    or any money-related topic.

    General:
    Greetings, casual talk, or anything unrelated
    to college rules or fees.

    Query: {last_message}

    Return only one word: academic, fee, or general.
    """

    response = llm.invoke(prompt)

    category = response.content.strip().lower()

    if "academic" in category:
        category = "academic"

    elif "fee" in category:
        category = "fee"

    else:
        category = "general"

    return {"query_type": category}


# ==========================================
# 8. ACADEMIC RAG NODE
# ==========================================

def academic_rag_node(state: State) -> dict:

    query = state["messages"][-1].content

    docs = academic_retriever.invoke(query)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    return {"retrieved_context": context}


# ==========================================
# 9. FEE RAG NODE
# ==========================================

def fee_rag_node(state: State) -> dict:

    query = state["messages"][-1].content

    docs = fee_retriever.invoke(query)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    return {"retrieved_context": context}


# ==========================================
# 10. GENERAL NODE
# ==========================================

def general_node(state: State) -> dict:

    return {
        "retrieved_context": "NO_RETRIEVAL_NEEDED"
    }


# ==========================================
# 11. RESPONSE NODE
# ==========================================

def response_node(state: State) -> dict:

    query = state["messages"][-1].content

    programme = state.get("programme", "Unknown")

    context = state["retrieved_context"]

    if context == "NO_RETRIEVAL_NEEDED":

        prompt = f"""
        You are a friendly college assistant
        talking to a {programme} student.

        Answer this question using your general knowledge.

        Question: {query}
        """

    else:

        prompt = f"""
        You are a college assistant helping a {programme} student.

        Answer using ONLY the following official college document context.
        Do not invent college rules, dates, or fee amounts.

        If the answer is not available in the context,
        clearly say that the information was not found
        in the provided college documents.

        If different programmes have different rules or fees,
        highlight the information relevant to {programme}.

        Context:
        {context}

        Question:
        {query}

        Give a clear, friendly and precise answer.
        """

    response = llm.invoke(prompt)

    return {
        "messages": [
            ("ai", response.content.strip())
        ]
    }


# ==========================================
# 12. ROUTER FUNCTION
# ==========================================

def route_query(state: State):

    if state["query_type"] == "academic":
        return "academic_rag"

    elif state["query_type"] == "fee":
        return "fee_rag"

    else:
        return "general"


# ==========================================
# 13. BUILD LANGGRAPH
# ==========================================

@st.cache_resource
def build_graph():

    graph = StateGraph(State)

    graph.add_node("classifier", classifier_node)
    graph.add_node("academic_rag", academic_rag_node)
    graph.add_node("fee_rag", fee_rag_node)
    graph.add_node("general", general_node)
    graph.add_node("response", response_node)

    graph.add_edge(START, "classifier")

    graph.add_conditional_edges(
        "classifier",
        route_query
    )

    graph.add_edge("academic_rag", "response")
    graph.add_edge("fee_rag", "response")
    graph.add_edge("general", "response")

    graph.add_edge("response", END)

    return graph.compile()


app = build_graph()


# ==========================================
# 14. SIDEBAR
# ==========================================

with st.sidebar:

    st.header("🎓 Student Profile")

    student_programme = st.selectbox(
        "Select your programme",
        ["BCA", "BBA", "B.Com (H)"]
    )

    st.divider()

    st.subheader("📚 Available Documents")

    st.write("📄 Academic Handbook")
    st.write("💰 Fee Structure")

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):

        st.session_state.chat_history = []

        st.rerun()

    st.caption("Powered by LangGraph + Groq + FAISS")


# ==========================================
# 15. CHAT HISTORY
# ==========================================

if "chat_history" not in st.session_state:

    st.session_state.chat_history = []


# Display previous messages

for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ==========================================
# 16. CHAT INPUT
# ==========================================

user_query = st.chat_input(
    "Ask about attendance, exams, fees, scholarships..."
)


if user_query:

    # Display user message

    st.session_state.chat_history.append(
        {
            "role": "user",
            "content": user_query
        }
    )

    with st.chat_message("user"):
        st.markdown(user_query)

    # Generate assistant response

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                result = app.invoke(
                    {
                        "programme": student_programme,
                        "messages": [
                            ("human", user_query)
                        ]
                    }
                )

                answer = result["messages"][-1].content

                st.markdown(answer)

                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": answer
                    }
                )

            except Exception as e:

                st.error(f"Something went wrong: {e}")
