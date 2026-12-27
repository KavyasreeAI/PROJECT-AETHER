import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

print("Loading AETHER AI model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32
)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()

print("AETHER AI model loaded successfully!")


def aether_chat(message, history):
    if not message.strip():
        return "Please enter your question."

    messages = [
        {
            "role": "system",
            "content": (
                "You are PROJECT AETHER, a helpful AI assistant. "
                "Give clear, accurate and practical answers. "
                "Never invent information."
            )
        }
    ]

    for item in history[-6:]:
        if isinstance(item, dict):
            role = item.get("role")
            content = item.get("content")

            if role in ["user", "assistant"] and isinstance(content, str):
                messages.append({
                    "role": role,
                    "content": content
                })

    messages.append({
        "role": "user",
        "content": message
    })

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_new_tokens=300,
            do_sample=True,
            temperature=0.7,
            top_p=0.9
        )

    response = tokenizer.decode(
        outputs[0][inputs.shape[-1]:],
        skip_special_tokens=True
    )

    return response


with gr.Blocks(
    theme=gr.themes.Soft(),
    title="PROJECT AETHER"
) as app:

    gr.Markdown("""
    # PROJECT AETHER
    ### Universal Intelligence
    Your AI-powered intelligent workspace.
    """)

    gr.ChatInterface(
        fn=aether_chat,
        title="AETHER AI Assistant",
        description="Ask questions and explore ideas with AETHER."
    )

app.launch()
