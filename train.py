import torch
from model import GPT

# Hyperparameters are deliberately modest for laptop/CPU experiments.
BATCH_SIZE = 32
BLOCK_SIZE = 128
MAX_STEPS = 3000
EVAL_INTERVAL = 300
EVAL_BATCHES = 30
LEARNING_RATE = 3e-4
EMBED_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 4
DROPOUT = 0.1

torch.manual_seed(1337)
device = "cuda" if torch.cuda.is_available() else "cpu"

with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s if c in stoi]
decode = lambda ids: "".join(itos[i] for i in ids)

data = torch.tensor(encode(text), dtype=torch.long)
if len(data) < BLOCK_SIZE + 2:
    raise ValueError("data.txt is too short. Add more text (at least block_size + 2 chars).")
split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]
# Ensure validation is sufficiently long for random sampling.
if len(val_data) <= BLOCK_SIZE:
    val_data = data

def get_batch(split_name):
    source = train_data if split_name == "train" else val_data
    ix = torch.randint(len(source) - BLOCK_SIZE - 1, (BATCH_SIZE,))
    x = torch.stack([source[i:i+BLOCK_SIZE] for i in ix])
    y = torch.stack([source[i+1:i+BLOCK_SIZE+1] for i in ix])
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss(model):
    model.eval()
    results = {}
    for split_name in ("train", "val"):
        losses = torch.zeros(EVAL_BATCHES)
        for k in range(EVAL_BATCHES):
            x, y = get_batch(split_name)
            _, loss = model(x, y)
            losses[k] = loss.item()
        results[split_name] = losses.mean().item()
    model.train()
    return results

model = GPT(vocab_size, EMBED_DIM, NUM_HEADS, NUM_LAYERS, BLOCK_SIZE, DROPOUT).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

for step in range(MAX_STEPS):
    if step % EVAL_INTERVAL == 0 or step == MAX_STEPS - 1:
        metrics = estimate_loss(model)
        print(f"step {step}: train={metrics['train']:.4f}, val={metrics['val']:.4f}")

    xb, yb = get_batch("train")
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

checkpoint = {
    "model": model.state_dict(),
    "chars": chars,
    "config": dict(embed_dim=EMBED_DIM, num_heads=NUM_HEADS, num_layers=NUM_LAYERS,
                   block_size=BLOCK_SIZE, dropout=DROPOUT, vocab_size=vocab_size),
}
torch.save(checkpoint, "checkpoint.pt")
print("Saved checkpoint.pt")
