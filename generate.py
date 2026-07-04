import sys
import torch
import torch.nn.functional as F
from pathlib import Path
from prepare_data import load_data
from model import ProteinGPT
from config import (
    CHECKPOINT_DIR, BLOCK_SIZE
)

PATH_DIR = Path(__file__).resolve().parent
DATA_DIR = PATH_DIR / 'data' / 'proteins.txt'

checkpoint_path = f'{CHECKPOINT_DIR}/best.pth'

device = 'cuda' if torch.cuda.is_available() else 'cpu'

_, _, encode, decode, vocab_size = load_data(DATA_DIR, train_data_size=0.9)

model = ProteinGPT(vocab_size=vocab_size).to(device)
model.load_state_dict(torch.load(checkpoint_path,map_location=device))


# Inference

@torch.no_grad()
def generate(model,encode,decode):

    model.eval()

    seed = sys.argv[1] if len(sys.argv) > 1 else 'M'
    max_new_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 200

    context = torch.tensor(encode(seed), dtype=torch.long).unsqueeze(0).to(device)

    for _ in range(max_new_tokens):
        if context.size(1) > BLOCK_SIZE:
            context = context[:,-BLOCK_SIZE:]
        logits, _ = model(context)
        logits = logits[:,-1,:]
        probs = F.softmax(logits,dim=-1)
        next_token = torch.multinomial(probs,num_samples=1)
        context = torch.cat([context,next_token],dim=1)

    generated = decode(context[0].tolist())
    print(f"Generated sequence:\n{generated}")
    

if __name__ == "__main__":
    generate(model,encode,decode)