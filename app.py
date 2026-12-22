import streamlit as st
import torch
import torch.nn as nn
from torch.nn import functional as F

# 1. Hyperparameters (MUST match what you used during training in Phase 4)
block_size = 64
n_embd = 128
n_head = 4
n_layer = 4
dropout = 0.1
device = "cuda" if torch.cuda.is_available() else "cpu"

# 2. Model Architecture (from Phase 3)
class Head(nn.Module):
    def __init__(self, head_size):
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
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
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
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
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


# 3. Load Checkpoint & Cache in Memory
@st.cache_resource
def load_model():
    ckpt = torch.load("minigpt.pt", map_location=device, weights_only=False)
    chars = ckpt["chars"]
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    # Auto-detect the weights key used when saving in Phase 4
    state_dict = (
        ckpt.get("model_state_dict")
        or ckpt.get("model")
        or ckpt.get("state_dict")
        or ckpt.get("weights")
    )
    if state_dict is None:
        raise KeyError(f"Could not find model weights. Available keys: {list(ckpt.keys())}")

    model = MiniGPT(len(chars)).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, stoi, itos


@torch.no_grad()
def generate_text(model, stoi, itos, prompt, max_new_tokens=200, temperature=0.8, top_k=20):
    encoded = [stoi[c] for c in prompt if c in stoi]
    if not encoded:
        encoded = [0]
    idx = torch.tensor([encoded], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / max(temperature, 1e-5)

        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")

        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)

    return "".join([itos[i] for i in idx[0].tolist()])


# 4. Streamlit Web UI
st.set_page_config(page_title="My Mini-LLM", page_icon="🤖")
st.title("🤖 My Mini-LLM")
st.write("A tiny GPT language model built from scratch in PyTorch.")

model, stoi, itos = load_model()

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
