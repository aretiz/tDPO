import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import AutoTokenizer, AutoModelForCausalLM, AdamW

# --- Config ---
MODEL_NAME = "nferruz/ProtGPT2"
CSV_FILE = "dataset_sft.csv"
MAX_LENGTH = 50
BATCH_SIZE = 4
EPOCHS = 3
LR = 1e-5
VALIDATION_EVERY_N_STEPS = 100
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAVE_PATH = "sft_model"

# --- Load tokenizer and model ---
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.config.pad_token_id = tokenizer.pad_token_id
model.to(DEVICE)

# --- Load AMP sequences (already jointly filtered) ---
df = pd.read_csv(CSV_FILE)
amp_sequences = df["AMP"].dropna().astype(str).str.strip().tolist()
amp_sequences = [s for s in amp_sequences if len(s) > 0]

# --- Dataset ---
class SFTDataset(Dataset):
    def __init__(self, sequences):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]

        enc = tokenizer(
            seq,
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)

        labels = input_ids.clone()
        labels[attention_mask == 0] = -100  # ignore padding only

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

# --- Train / validation split ---
dataset = SFTDataset(amp_sequences)
val_size = int(0.1 * len(dataset))
train_size = len(dataset) - val_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=1)

optimizer = AdamW(model.parameters(), lr=LR)

# --- Evaluation ---
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    losses = []
    for batch in loader:
        outputs = model(
            input_ids=batch["input_ids"].to(DEVICE),
            attention_mask=batch["attention_mask"].to(DEVICE),
            labels=batch["labels"].to(DEVICE),
        )
        losses.append(outputs.loss.item())
    model.train()
    return sum(losses) / len(losses)

best_val_loss = float("inf")
global_step = 0

# --- Training ---
for epoch in range(EPOCHS):
    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    for batch in train_loader:
        global_step += 1

        outputs = model(
            input_ids=batch["input_ids"].to(DEVICE),
            attention_mask=batch["attention_mask"].to(DEVICE),
            labels=batch["labels"].to(DEVICE),
        )

        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        print(f"Step {global_step} | Train loss: {loss.item():.4f}")

        if global_step % VALIDATION_EVERY_N_STEPS == 0:
            val_loss = evaluate(model, val_loader)
            print(f"Validation loss: {val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                model.save_pretrained(SAVE_PATH)
                tokenizer.save_pretrained(SAVE_PATH)
                print("Best SFT model saved")

print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
