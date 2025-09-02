from fastapi import FastAPI, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langchain.memory import ConversationBufferMemory
from langchain.agents import initialize_agent, Tool
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings.base import Embeddings
import os
from openai import OpenAI
from langchain.chat_models.base import BaseChatModel
from langchain.schema import AIMessage, HumanMessage, ChatResult, ChatGeneration

# Gemini client (OpenAI-compatible)
gemini_client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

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

# Custom Gemini Embeddings
class GeminiEmbeddings(Embeddings):
    def embed_documents(self, texts):
        batch_size = 100
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            resp = gemini_client.embeddings.create(
                model="text-embedding-004", 
                input=batch
            )
            embeddings.extend([e.embedding for e in resp.data])
        return embeddings

    def embed_query(self, text):
        resp = gemini_client.embeddings.create(
            model="text-embedding-004", 
            input=[text]
        )
        return resp.data[0].embedding


# Custom Gemini Chat
from langchain.chat_models.base import BaseChatModel
from langchain.schema import AIMessage, HumanMessage, ChatResult, ChatGeneration

class GeminiChat(BaseChatModel):
    def _llm_type(self) -> str:
        return "gemini-chat"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        # Convert LangChain messages to OpenAI-style format
        formatted_messages = []
        for m in messages:
            if isinstance(m, HumanMessage):
                formatted_messages.append({"role": "user", "content": m.content})
            elif isinstance(m, AIMessage):
                formatted_messages.append({"role": "assistant", "content": m.content})
            else:
                formatted_messages.append({"role": "user", "content": str(m)})

        resp = gemini_client.chat.completions.create(
            model="gemini-2.0-flash",
            messages=formatted_messages,
            temperature=0,
        )

        output_text = resp.choices[0].message.content

        # ✅ Wrap in ChatResult → ChatGeneration → AIMessage
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=output_text))]
        )

@app.post("/upload_pdf/")
async def upload_pdf(file: UploadFile):
    """Upload and process a PDF document."""
    global vectorstore
    try:
        UPLOAD_DIR = "backend/data"
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        file_path = os.path.join(UPLOAD_DIR, file.filename)

        with open(file_path, "wb") as f:
            f.write(await file.read())

        loader = PyPDFLoader(file_path)
        documents = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        docs = splitter.split_documents(documents)

        embeddings = GeminiEmbeddings()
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

        llm = GeminiChat()

        agent = initialize_agent(
            tools,
            llm,
            agent="chat-conversational-react-description",
            memory=memory,
            verbose=True
        )

        response = agent.run(query)
        return {"answer": response}
    except Exception as e:
        return {"error": str(e)}
