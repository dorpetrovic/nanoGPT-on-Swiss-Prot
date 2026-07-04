from pathlib import Path
import torch
import torch.optim as optim
import matplotlib.pyplot as plt
import math

from prepare_data import get_batch, load_data
from model import ProteinGPT
from config import (
    BLOCK_SIZE, BATCH_SIZE, MAX_ITERS,
    EVAL_EVERY, EVAL_ITERS, LEARNING_RATE,
    CHECKPOINT_DIR
)

PATH_DIR = Path(__file__).resolve().parent
DATA_DIR = PATH_DIR / 'data' / 'proteins.txt'
LOGS_DIR = PATH_DIR / 'logs'
save_path = LOGS_DIR/'loss_curve.png'

device = 'cuda' if torch.cuda.is_available() else 'cpu'

@torch.no_grad()
def estimate_loss(model,train_data,val_data):
    model.eval()
    avg_losses = {}
    
    for split in ['train','val']:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            x, y = get_batch(split=split,train_data=train_data,val_data=val_data,
                                block_size=BLOCK_SIZE, batch_size=BATCH_SIZE)
            x, y = x.to(device), y.to(device)
            _, loss = model(x,y)
            losses[k] = loss.item()
        avg_losses[split] = losses.mean().item()
    model.train()
    return avg_losses            

def plot_loss_curve(eval_steps,train_losses,val_losses,save_pth):
    plt.figure(figsize=(10,6))
    plt.plot(eval_steps, train_losses, label='Train loss', color='red')
    plt.plot(eval_steps, val_losses, label='Val loss', color='blue')
    plt.xlabel('Step')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss Curve')
    plt.legend()
    plt.grid(True,alpha=0.3)
    plt.savefig(save_pth,dpi=150,bbox_inches='tight')
    plt.close()
    print(f"Loss curve saved to {save_pth}")


def train():
    
    print(f"Device: {device}")

    # Loading train and validation data
    train_data, val_data, encode, decode, vocab_size  = load_data(DATA_DIR, train_data_size=0.9)

    # Load model
    model = ProteinGPT(vocab_size).to(device)

    # Optimization function
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # Checkpoint dir
    Path(CHECKPOINT_DIR).mkdir(parents=True,exist_ok=True)
    Path(LOGS_DIR).mkdir(parents=True, exist_ok=True)


    # Training loop
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    eval_steps = []


    for step in range(MAX_ITERS):

    #Evaluation step

        if step % EVAL_EVERY == 0:
            avg_losses = estimate_loss(model,train_data,val_data)
            
            train_losses.append(avg_losses['train'])
            val_losses.append(avg_losses['val'])
            eval_steps.append(step)

            print(f"Step {step:5d} | train {avg_losses['train']:.4f} | val {avg_losses['val']:.4f}")

            if avg_losses['val'] < best_val_loss:
                best_val_loss = avg_losses['val']
                torch.save(model.state_dict(), f'{CHECKPOINT_DIR}/best.pth')
                print(f"Saved best model (val={best_val_loss:.4f})")
            
    #Training step

        #Load batches
        x, y = get_batch(split='train',train_data=train_data,val_data=val_data,
                    block_size=BLOCK_SIZE, batch_size=BATCH_SIZE)
        
        x, y = x.to(device), y.to(device)

        # Forward pass
        logits, loss = model(x,y)

        # Backward pass 
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()   

    plot_loss_curve(eval_steps,train_losses,val_losses,save_path)
    print(f"\n Training complete. Best val loss {best_val_loss:.4f}")



if __name__ == '__main__':
    train()