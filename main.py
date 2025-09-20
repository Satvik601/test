from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
import os
from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq

# Load your custom dataset
loader = TextLoader("knowledge.txt")  
docs = loader.load()
print(len(docs))

# Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    add_start_index=True
)
all_splits = text_splitter.split_documents(docs)
print(f"Split into {len(all_splits)} chunks")

# Embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Vector store
vector_store = InMemoryVectorStore(embeddings)
document_ids = vector_store.add_documents(all_splits)

# Load environment variables from .env
load_dotenv(".env")
groq_api_key = os.getenv("GROQ_API_KEY")

# Initialize Groq LLM
llm = ChatGroq(
    model="llama-3.1-8b-instant",   # Groq fast model
    api_key=groq_api_key
)

# Define a custom prompt
custom_prompt = PromptTemplate(
    template="""You are a helpful assistant answering questions about rockfall and its precautions.
Provide a concise, complete answer in bullet points or short sentences. 
Do not cut off words or headings. Ensure the response ends with a full word or sentence.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question:
{question}

Answer:""",
    input_variables=["context", "question"],
)

# Build Retrieval-QA chain
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vector_store.as_retriever(search_kwargs={"k": 10}),
    chain_type_kwargs={"prompt": custom_prompt},
    return_source_documents=True,  # keep True if you still want them internally
)

# Clean incomplete endings
def clean_output(text: str) -> str:
    text = text.strip()
    if text and not text[-1].isalnum() and text[-1] not in ".!?":
        text = text.rsplit(" ", 1)[0]
    return text

# Example query
query = "What are the most important precautions a person should take during rockfall"
response = qa.invoke({"query": query})

# Print only the clean answer (no sources)
answer = clean_output(response["result"])
print("Answer:\n", answer)
