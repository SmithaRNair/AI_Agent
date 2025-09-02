import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.title("🤖 Gemini AI Agent with PDF + Tools")

# Upload PDF
uploaded_file = st.file_uploader("📄 Upload a PDF", type="pdf")
if uploaded_file:
    with st.spinner("Processing PDF... ⏳"):
        files = {"file": (uploaded_file.name, uploaded_file, "application/pdf")}
        res = requests.post(f"{API_URL}/upload_pdf/", files=files)
        st.write(res.json())

# Keep chat history
if "messages" not in st.session_state:
    st.session_state["messages"] = []

query = st.text_input("💬 Ask a question about the PDF or general queries:")

if st.button("Send"):
    if query:
        with st.spinner("Thinking... ⏳"):
            res = requests.post(f"{API_URL}/chat/", params={"query": query})
            answer = res.json().get("answer", res.json().get("error"))
            st.session_state["messages"].append(("You", query))
            st.session_state["messages"].append(("Agent", answer))

# Display conversation
st.subheader("Conversation")
for role, msg in st.session_state["messages"]:
    if role == "You":
        st.markdown(f"**🧑 You:** {msg}")
    else:
        st.markdown(f"**🤖 Agent:** {msg}")
