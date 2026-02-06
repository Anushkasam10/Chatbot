import os
import gradio as gr
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

# Load Groq Key from HuggingFace Secrets
groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY not found. Please add it in HuggingFace Secrets!")

# LLM Model
model = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="llama-3.1-8b-instant"
)

# Prompt Template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Always answer in {language}. Use conversation history."),
    ("placeholder", "{messages}"),
    ("human", "{user_input}")
])

# 🔵 Memory variable (kept outside the function)
memory = []


def chat(user_input, language):
    global memory

    # Add user message to memory
    memory.append(HumanMessage(content=user_input))

    # Build chain input
    chain_input = {
        "messages": memory,
        "user_input": user_input,
        "language": language
    }

    # Ask model
    response = model.invoke(prompt.format(**chain_input))

    # Add bot reply to memory
    bot_reply = response.content
    memory.append(AIMessage(content=bot_reply))

    # Return updated chat history for Gradio Chatbot
    chat_history = []
    for msg in memory:
        if isinstance(msg, HumanMessage):
            chat_history.append(("user", msg.content))
        else:
            chat_history.append(("assistant", msg.content))

    return chat_history


def clear_memory():
    global memory
    memory = []
    return []


# ------------------ UI ------------------
with gr.Blocks(title="AI Chatbot with Memory") as demo:
    gr.Markdown("<h1>🤖 AI Chatbot with Memory</h1>")
    
    language = gr.Dropdown(
        ["English", "Hindi"],
        value="English",
        label="Choose Response Language"
    )

    chatbot = gr.Chatbot(height=450)

    msg_box = gr.Textbox(placeholder="Type your message...", label="Message")

    send_btn = gr.Button("Send")
    clear_btn = gr.Button("Clear Chat")

    send_btn.click(fn=chat, inputs=[msg_box, language], outputs=chatbot)
    clear_btn.click(fn=clear_memory, inputs=None, outputs=chatbot)

demo.launch()
