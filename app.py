import gradio as gr

def aether_chat(message):
    if not message.strip():
        return "Please enter your question."

    if callable(globals().get("aether_think")):
        return str(aether_think(message))

    return "AETHER AI engine is not connected yet."

with gr.Blocks(
    theme=gr.themes.Soft(),
    title="PROJECT AETHER"
) as app:

    gr.Markdown("""
    # PROJECT AETHER
    ### Universal Intelligence
    Your unified AI workspace.
    """)

    chatbot = gr.ChatInterface(
        fn=lambda message, history: aether_chat(message),
        title="AETHER AI Assistant"
    )

app.launch()
