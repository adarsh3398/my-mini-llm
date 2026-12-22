import streamlit as st
import torch
import torch.nn as nn
from torch.nn import functional as F

dropout = 0.1
device = "cuda" if torch.cuda.is_available() else "cpu"


class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        return wei @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, num_heads, head_size, block_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(n_embd, head_size, block_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_embd, n_head, head_size, block_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab_size, block_size, n_embd, n_head, n_layer):
        super().__init__()
        self.block_size = block_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss


@st.cache_resource
def load_model():
    ckpt = torch.load("minigpt.pt", map_location=device, weights_only=False)
    chars = ckpt["chars"]
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    state_dict = (
        ckpt.get("model_state_dict")
        or ckpt.get("model")
        or ckpt.get("state_dict")
        or ckpt.get("weights")
    )
    if state_dict is None:
        return None, None, None, f"Could not find weights. Keys: {list(ckpt.keys())}"

    # Auto-infer hyperparameters from the saved tensors
    try:
        n_embd = state_dict["token_embedding_table.weight"].shape[1]
        block_size = state_dict["position_embedding_table.weight"].shape[0]
        n_layer = max(int(k.split(".")[1]) for k in state_dict if k.startswith("blocks.")) + 1
        n_head = max(int(k.split(".")[4]) for k in state_dict if k.startswith("blocks.0.sa.heads.")) + 1

        model = MiniGPT(len(chars), block_size, n_embd, n_head, n_layer).to(device)
        model.load_state_dict(state_dict)
        model.eval()
        return model, stoi, itos, None
    except Exception as e:
        saved_keys = list(state_dict.keys())[:10]
        return None, None, None, f"{type(e).__name__}: {e}\n\nFirst 10 saved keys: {saved_keys}"


@torch.no_grad()
def generate_text(model, stoi, itos, prompt, max_new_tokens=200, temperature=0.8, top_k=20):
    encoded = [stoi[c] for c in prompt if c in stoi]
    if not encoded:
        encoded = [0]
    idx = torch.tensor([encoded], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / max(temperature, 1e-5)

        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")

        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)

    return "".join([itos[i] for i in idx[0].tolist()])


st.set_page_config(page_title="My Mini-LLM", page_icon="🤖")
st.title("🤖 My Mini-LLM")
st.write("A tiny GPT language model built from scratch in PyTorch.")

model, stoi, itos, error = load_model()
if error:
    st.error("Model failed to load:")
    st.code(error)
    st.stop()

prompt = st.text_area("Enter a starting prompt:", value="ROMEO:\n", height=100)
col1, col2 = st.columns(2)
with col1:
    max_tokens = st.slider("Max new characters", 50, 500, 200)
with col2:
    temperature = st.slider("Temperature (creativity)", 0.2, 1.5, 0.8, 0.1)

if st.button("Generate", type="primary"):
    with st.spinner("Generating..."):
        output = generate_text(model, stoi, itos, prompt, max_tokens, temperature)
    st.subheader("Generated Text")
    st.code(output, language=None)
