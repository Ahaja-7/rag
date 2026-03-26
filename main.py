from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

# 1. 문서 로드
loader = TextLoader("data.txt", encoding="utf-8")
documents = loader.load()

# 2. 문서 분할
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
docs = text_splitter.split_documents(documents)

# 3. 임베딩
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 4. 벡터 DB
vectorstore = FAISS.from_documents(docs, embeddings)

# 5. Retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 6. 로컬 LLM (무료)
llm = Ollama(model="llama3")

# 7. RAG 체인
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever
)

# 8. 질문
query = "머신러닝 시험범위는?"
result = qa_chain.run(query)

print(result)
