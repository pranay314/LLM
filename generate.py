import argparse
import torch
from model import GPT

parser = argparse.ArgumentParser()
parser.add_argument("--prompt", default="The ")
parser.add_argument("--max_new_tokens", type=int, default=300)
parser.add_argument("--temperature", type=float, default=0.8)
args = parser.parse_args()

checkpoint = torch.load("checkpoint.pt", map_location="cpu", weights_only=False)
chars = checkpoint["chars"]
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
config = checkpoint["config"]
model = GPT(config["vocab_size"], config["embed_dim"], config["num_heads"],
            config["num_layers"], config["block_size"], config["dropout"])
model.load_state_dict(checkpoint["model"])
model.eval()

prompt_ids = [stoi[c] for c in args.prompt if c in stoi]
if not prompt_ids:
    prompt_ids = [0]
idx = torch.tensor([prompt_ids], dtype=torch.long)
out = model.generate(idx, args.max_new_tokens, args.temperature)
print("".join(itos[i] for i in out[0].tolist()))
