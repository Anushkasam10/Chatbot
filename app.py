import os
import gradio as gr
from openai import OpenAI
from config import SUPPORTED_LANGUAGES, DEFAULT_LANGUAGE

# Load OpenAI key
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Chat memory in OPENAI format
conversation = []

SYSTEM_PROMPT = """
You are a polite, professional, helpful AI assistant.
Always reply in {language}.
Keep responses concise, friendly and respectful.
"""


def chat_fn(user_input, language, chat_history):

    # Build messages list for OpenAI
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(language=language)}]

    # Add stored conversation
    messages.extend(conversation)

    # Add new user message
    messages.append({"role": "user", "content": user_input})

    # Call OpenAI API
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages
    )

    bot_reply = response.choices[0].message.content

    # Save to memory
    conversation.append({"role": "user", "content": user_input})
    conversation.append({"role": "assistant", "content": bot_reply})

    # Update UI history: (user_message, bot_message)
    chat_history.append((user_input, bot_reply))

    return chat_history, gr.update(value="")  # Clear textbox


def clear_history():
    conversation.clear()
    return [], ""


# UI -----------------------------
with gr.Blocks() as demo:

    gr.Markdown("## 🤖 AI Chatbot")

    language = gr.Dropdown(
        choices=SUPPORTED_LANGUAGES,
        value=DEFAULT_LANGUAGE,
        label="Choose Response Language"
    )

    # FIX: remove type="messages"
    chatbot = gr.Chatbot(height=450)

    msg = gr.Textbox(label="Message", placeholder="Type your message...")

    send = gr.Button("Send")
    clear = gr.Button("Clear")

    msg.submit(chat_fn, [msg, language, chatbot], [chatbot, msg])
    send.click(chat_fn, [msg, language, chatbot], [chatbot, msg])
    clear.click(clear_history, outputs=[chatbot, msg])


demo.launch(server_name="0.0.0.0", server_port=7860)
