import os
import gradio as gr
from openai import OpenAI
from config import SUPPORTED_LANGUAGES, DEFAULT_LANGUAGE

# Load OpenAI key
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Chat memory in OPENAI message format
conversation = []


SYSTEM_PROMPT = """
You are a polite, professional, helpful AI assistant.
Always reply in {language}.
Keep responses concise, friendly and respectful.
"""


def chat_fn(user_input, language, chat_history):

    # Build OpenAI messages
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(language=language)}]

    # Add past memory
    messages.extend(conversation)

    # Add latest user query
    messages.append({"role": "user", "content": user_input})

    # Call OpenAI
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages
    )

    bot_reply = response.choices[0].message.content

    # Store in memory
    conversation.append({"role": "user", "content": user_input})
    conversation.append({"role": "assistant", "content": bot_reply})

    # Update chat UI
    chat_history.append(("user", user_input))
    chat_history.append(("assistant", bot_reply))

    return chat_history, gr.update(value="")   # clears input box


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

    chatbot = gr.Chatbot(type="messages", height=450)

    msg = gr.Textbox(label="Message", placeholder="Type your message...")

    send = gr.Button("Send")
    clear = gr.Button("Clear")

    # Enter key
    msg.submit(chat_fn, [msg, language, chatbot], [chatbot, msg])

    # Click button
    send.click(chat_fn, [msg, language, chatbot], [chatbot, msg])

    clear.click(clear_history, outputs=[chatbot, msg])


demo.launch(server_name="0.0.0.0", server_port=7860)
