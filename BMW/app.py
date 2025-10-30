import streamlit as st
import pandas as pd
import os
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceHubEmbeddings
from langchain_community.chat_models import HuggingFaceHub
from langchain.vectorstores import Chroma
from langchain.chains import RetrievalQA

# -------------------------------------------
# 🔐 Step 1: Set Hugging Face API Key
# -------------------------------------------
os.environ["HUGGINGFACEHUB_API_TOKEN"] = ""

# -------------------------------------------
# 🚘 Step 2: Streamlit UI
# -------------------------------------------
st.set_page_config(page_title="BMW Car Chatbot", page_icon="🚗", layout="centered")
st.markdown("<h1 style='text-align: center;'>🚗 BMW Car Info Chatbot</h1>", unsafe_allow_html=True)

# -------------------------------------------
# 📂 Step 3: Load dataset
# -------------------------------------------
DATA_PATH = r"C:\Users\user\Desktop\tesla\BMW\bmw.xlsx"  # change this path

try:
    if DATA_PATH.endswith(".csv"):
        df = pd.read_csv(DATA_PATH)
    else:
        df = pd.read_excel(DATA_PATH)
except Exception as e:
    st.error(f"❌ Error loading dataset: {e}")
    st.stop()

# -------------------------------------------
# 🧠 Step 4: Prepare text data
# -------------------------------------------
text_data = ""
for _, row in df.iterrows():
    row_text = " | ".join([f"{col}: {row[col]}" for col in df.columns if pd.notna(row[col])])
    text_data += row_text + "\n"

# -------------------------------------------
# 🧮 Step 5: Create embeddings & retriever
# -------------------------------------------
@st.cache_resource(show_spinner=False)
def create_vector_db(text_data):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = text_splitter.split_text(text_data)

    embeddings = HuggingFaceHubEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = Chroma.from_texts(chunks, embeddings)
    retriever = db.as_retriever(search_kwargs={"k": 3})

    llm = HuggingFaceHub(
        repo_id="google/flan-t5-large",  # a free, general-purpose text model
        model_kwargs={"temperature": 0.2, "max_length": 256}
    )

    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
    return qa_chain

qa_chain = create_vector_db(text_data)

# -------------------------------------------
# 💬 Step 6: Chat UI
# -------------------------------------------
st.subheader("💬 Ask me about BMW cars:")

user_query = st.text_input("Your question:", placeholder="e.g., What is the price of BMW X5 in Germany?")

if st.button("Get Answer 🚀"):
    if not user_query.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Thinking... 🤔"):
            try:
                answer = qa_chain.run(user_query)
                st.text_area("Answer:", answer, height=150)
            except Exception as e:
                st.error(f"Error: {e}")
