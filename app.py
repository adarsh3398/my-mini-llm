import streamlit as st
import torch
from torch.nn import functional as F
# Note: Paste the Head, MultiHeadAttention, FeedForward, Block, and MiniGPT
# classes from Phase 3 (Parts 1 & 2) directly above this line in app.py.

device = "cpu"
block_size = 128

@st.cache_resource
def load_model():
    ckpt = torch.load("minigpt.pt", map_location=device)
    chars = ckpt["chars"]
    global vocab_size
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    model = MiniGPT().to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, stoi, itos

model, stoi, itos = load_model()
encode = lambda s: [stoi[c] for c in s if c in stoi]
decode = lambda l: "".join([itos[i] for i in l])

@torch.no_grad()
def generate_text(prompt, max_tokens, temperature):
    tokens = encode(prompt) or [0]
    idx = torch.tensor([tokens], dtype=torch.long, device=device)
    for _ in range(int(max_tokens)):
        logits = model(idx[:, -block_size:])[0][:, -1, :] / float(temperature)
        v, _ = torch.topk(logits, min(40, logits.size(-1)))
        logits[logits < v[:, [-1]]] = -float("Inf")
        idx_next = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)
    return decode(idx[0].tolist())

st.title("My First Mini-LLM (Built from Scratch)")
prompt = st.text_area("Starting Prompt", value="ROMEO:\n")
max_tokens = st.slider("Max New Tokens", 50, 500, 200, step=10)
temperature = st.slider("Temperature", 0.2, 1.5, 0.8, step=0.1)

if st.button("Generate Text"):
    if not prompt.strip():
        st.warning("Please enter a starting prompt (e.g., ROMEO:).")
    else:
        st.text_area("Mini-GPT Output", generate_text(prompt, max_tokens, temperature), height=250)
