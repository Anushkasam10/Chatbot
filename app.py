import os
import gradio as gr
from openai import OpenAI
from config import SUPPORTED_LANGUAGES, DEFAULT_LANGUAGE

# Load OpenAI key
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

conversation = []   # memory


SYSTEM_PROMPT = """
You are a polite, professional and friendly AI assistant.
Always respond in {language}.
Keep replies concise, clear and helpful.
"""


def chat_fn(user_input, language):

    # build OpenAI message format
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(language=language)}
    ]

    # Add previous chat memory
    messages.extend(conversation)

    # Add user message
    messages.append({"role": "user", "content": user_input})

    # Call OpenAI
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages
    )

    bot_reply = response.choices[0].message.content

    # update memory-----
    conversation.append({"role": "user", "content": user_input})
    conversation.append({"role": "assistant", "content": bot_reply})

    return bot_reply, gr.update(value="")   # Clear input box


def clear_history():
    conversation.clear()
    return [], ""


# -------- UI ----------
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

    # ENTER + button click
    msg.submit(chat_fn, inputs=[msg, language], outputs=[chatbot, msg])
    send.click(chat_fn, inputs=[msg, language], outputs=[chatbot, msg])

    clear.click(clear_history, outputs=[chatbot, msg])


demo.launch(server_name="0.0.0.0", server_port=7860)
