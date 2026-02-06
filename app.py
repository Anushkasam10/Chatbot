import os
import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

# Read HF secret
groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    st.error("GROQ_API_KEY not found. Please add it in HuggingFace Secrets!")
    st.stop()

model = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="llama-3.1-8b-instant"
)

st.set_page_config(page_title="AI Chatbot (with memory)", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Always answer in {language}. Use conversation history."),
    ("placeholder", "{messages}"),
    ("human", "{user_input}")
])

with st.sidebar:
    st.header("Settings")
    language = st.selectbox("Choose response language:", ["English", "Hindi"])

st.title("🤖 AI Chatbot with Memory")

for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.write(msg.content)

user_input = st.chat_input("Type your message...")

if user_input:
    st.session_state.messages.append(HumanMessage(content=user_input))

    chain_input = {
        "messages": st.session_state.messages,
        "user_input": user_input,
        "language": language
    }

    response = model.invoke(prompt.format(**chain_input))

    bot_msg = AIMessage(content=response.content)
    st.session_state.messages.append(bot_msg)

    with st.chat_message("assistant"):
        st.write(response.content)
