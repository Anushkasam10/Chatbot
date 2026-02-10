import os
import gradio as gr
from openai import OpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from config import SUPPORTED_LANGUAGES, DEFAULT_LANGUAGE

# Load OpenAI API key
openai_api_key = os.getenv("OPENAI_API_KEY")

client = OpenAI(api_key=openai_api_key)

# Memory list
conversation = []

# Updated system prompt
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a polite, professional, and highly helpful AI assistant. "
     "Always respond in {language}. Be concise, respectful, and accurate."),
    ("placeholder", "{messages}"),
    ("human", "{user_input}")
])


def chat_fn(user_input, language):

    # Append user message to memory
    conversation.append(HumanMessage(content=user_input))

    chain_input = {
        "messages": conversation,
        "user_input": user_input,
        "language": language
    }

    full_prompt = prompt.format(**chain_input)

    # Convert LangChain messages → OpenAI format
    message_payload = []
    for msg in full_prompt.to_messages():
        role = "user" if msg.type == "human" else "system"
        if msg.type == "ai":
            role = "assistant"
        message_payload.append({"role": role, "content": msg.content})

    # Make OpenAI request
    response = client.chat.completions.create(
        model="gpt-4o-mini",   # change to any paid OpenAI model
        messages=message_payload
    )

    bot_reply = response.choices[0].message.content

    # Add assistant reply to memory
    conversation.append(AIMessage(content=bot_reply))

    # Send reply to UI & clear input field
    return bot_reply, gr.update(value="")


def clear_history():
    conversation.clear()
    return "", ""


# -------- UI --------
with gr.Blocks() as demo:

    gr.Markdown("## 🤖 AI Chatbot")

    language = gr.Dropdown(
        choices=SUPPORTED_LANGUAGES,
        value=DEFAULT_LANGUAGE,
        label="Choose Response Language"
    )

    chatbot = gr.Chatbot(height=450)

    msg = gr.Textbox(label="Message", placeholder="Type here...")

    send_btn = gr.Button("Send")
    clear_btn = gr.Button("Clear")

    # ENTER key + Send button
    msg.submit(chat_fn, inputs=[msg, language], outputs=[chatbot, msg])
    send_btn.click(chat_fn, inputs=[msg, language], outputs=[chatbot, msg])

    clear_btn.click(clear_history, outputs=[chatbot, msg])


demo.launch(server_name="0.0.0.0", server_port=7860)
