import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.title("📄 AI Agent with PDF + Tools")

# Upload PDF
uploaded_file = st.file_uploader("Upload a PDF", type="pdf")
if uploaded_file:
    
    files = {"file": (uploaded_file.name, uploaded_file, "application/pdf")}
    
    res = requests.post(f"{API_URL}/upload_pdf/", files={"file": uploaded_file})
    st.write(res.json())

# Chat
if "messages" not in st.session_state:
    st.session_state["messages"] = []

query = st.text_input("Ask a question about the PDF or general queries:")

if st.button("Send"):
    if query:
        res = requests.post(f"{API_URL}/chat/", params={"query": query})
        answer = res.json().get("answer", res.json().get("error"))
        st.session_state["messages"].append(("You", query))
        st.session_state["messages"].append(("Agent", answer))

# Display conversation
for role, msg in st.session_state["messages"]:
    st.write(f"**{role}:** {msg}")
