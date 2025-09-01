from fastapi import FastAPI, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langchain.chat_models import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.agents import initialize_agent, Tool
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings.openai import OpenAIEmbeddings
import os
from dotenv import load_dotenv
load_dotenv()


# Initialize FastAPI
app = FastAPI()

# Allow frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
vectorstore = None
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

@app.post("/upload_pdf/")
async def upload_pdf(file: UploadFile):
    """Upload and process a PDF document."""
    global vectorstore
    try:
        # Save uploaded file
        UPLOAD_DIR = "backend/data"
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        
        with open(file_path, "wb") as f:
            f.write(await file.read())

        # Load and split PDF
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        docs = splitter.split_documents(documents)

        # Store in FAISS vector DB
       
        embeddings = OpenAIEmbeddings()

        vectorstore = FAISS.from_documents(docs, embeddings)

        return {"message": "PDF uploaded and indexed successfully"}
    except Exception as e:
        return {"error": str(e)}

@app.post("/chat/")
async def chat(query: str):
    """Ask questions about the PDF or general queries."""
    try:
        if not vectorstore:
            return {"error": "Please upload a PDF first."}

        retriever = vectorstore.as_retriever()

        # Simple calculator tool
        def simple_calculator(expression: str):
            try:
                return str(eval(expression))
            except Exception:
                return "Error: invalid expression"

        tools = [
            Tool(
                name="Document Retriever",
                func=lambda q: [d.page_content for d in retriever.get_relevant_documents(q)],
                description="Retrieve information from the uploaded PDF"
            ),
            Tool(
                name="Calculator",
                func=simple_calculator,
                description="Useful for evaluating math expressions"
            )
        ]

        llm = ChatOpenAI(temperature=0, model="gpt-3.5-turbo")

        agent = initialize_agent(
            tools, #Document retriever + calculator
            llm, #ChatGPT
            agent="chat-conversational-react-description", #agent type
            memory=memory, #remembers previous messages
            verbose=True #prints reasoning steps in console (useful for debugging)
        )

        response = agent.run(query)
        return {"answer": response}
    except Exception as e:
        return {"error": str(e)}
