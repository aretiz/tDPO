import torch
import pandas as pd
import random
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.optim import AdamW
import torch.nn.functional as F
import os

# --- Config ---
SFT_MODEL_PATH = "nferruz/ProtGPT2"
CSV_FILE = "dataset.csv"
MAX_LENGTH = 25
EPOCHS = 3
LR = 5e-5
PATIENCE = 10
VAL_SPLIT = 0.2
VALIDATION_EVERY_N_STEPS = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Property-specific betas 
BETA_MAP = {
    "AMP": 1.5,
    "Non-Toxin": 0.8,
    "Stable": 1.0,
    "Soluble": 0.8
}

BATCH_SIZES = {
    "AMP": 4,
    "Non-Toxin": 4,
    "Stable": 4,
    "Soluble": 4
}

NEGATIVE_MAP = {
    "AMP": "Non-AMP",
    "Non-Toxin": "Toxin",
    "Stable": "Unstable",
    "Soluble": "Non-Soluble"
}

print(f"Device: {DEVICE}")

# Load models
tokenizer = AutoTokenizer.from_pretrained(SFT_MODEL_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Reference model (frozen)
reference_model = AutoModelForCausalLM.from_pretrained(SFT_MODEL_PATH)
reference_model.config.pad_token_id = tokenizer.pad_token_id
reference_model.to(DEVICE).eval()
for p in reference_model.parameters():
    p.requires_grad = False

# Trainable model
model = AutoModelForCausalLM.from_pretrained(SFT_MODEL_PATH)
model.config.pad_token_id = tokenizer.pad_token_id
model.to(DEVICE)


class CorrectedDPODataset:
    """DPO Dataset with proper masking"""

    def __init__(self, df, max_samples=1000):
        self.data_by_property = {}

        for label in NEGATIVE_MAP.keys():
            pos_list = df[label].dropna().astype(str).str.strip().tolist()
            neg_list = df[NEGATIVE_MAP[label]].dropna().astype(str).str.strip().tolist()

            # Filter empty sequences
            pos_list = [seq for seq in pos_list if len(seq) > 0]
            neg_list = [seq for seq in neg_list if len(seq) > 0]

            # Create pairs
            min_len = min(len(pos_list), len(neg_list), max_samples)
            pairs = [(pos_list[i], neg_list[i]) for i in range(min_len)]
            random.shuffle(pairs)

            self.data_by_property[label] = pairs
            print(f"{label}: {len(pairs)} pairs")

    def create_labels_with_masking(self, input_ids, attention_mask):
        """Create properly masked labels for DPO loss calculation"""
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100  # ignore pad tokens
        return labels

    def sample_batch(self, batch_sizes):
        batch = []
        property_labels = []

        for label, size in batch_sizes.items():
            if label not in self.data_by_property or len(self.data_by_property[label]) == 0:
                continue

            samples = random.choices(self.data_by_property[label], k=size)
            batch.extend(samples)
            property_labels.extend([label] * len(samples))

        # Encode batch
        chosen_ids, chosen_mask, chosen_labels = [], [], []
        rejected_ids, rejected_mask, rejected_labels = [], [], []

        for chosen_seq, rejected_seq in batch:
            # Encode chosen sequence
            chosen_enc = tokenizer(
                chosen_seq, truncation=True, max_length=MAX_LENGTH,
                padding="max_length", return_tensors="pt"
            )
            chosen_input_ids = chosen_enc["input_ids"].squeeze(0)
            chosen_attention_mask = chosen_enc["attention_mask"].squeeze(0)
            chosen_labels_masked = self.create_labels_with_masking(
                chosen_input_ids, chosen_attention_mask
            )

            chosen_ids.append(chosen_input_ids)
            chosen_mask.append(chosen_attention_mask)
            chosen_labels.append(chosen_labels_masked)

            # Encode rejected sequence
            rejected_enc = tokenizer(
                rejected_seq, truncation=True, max_length=MAX_LENGTH,
                padding="max_length", return_tensors="pt"
            )
            rejected_input_ids = rejected_enc["input_ids"].squeeze(0)
            rejected_attention_mask = rejected_enc["attention_mask"].squeeze(0)
            rejected_labels_masked = self.create_labels_with_masking(
                rejected_input_ids, rejected_attention_mask
            )

            rejected_ids.append(rejected_input_ids)
            rejected_mask.append(rejected_attention_mask)
            rejected_labels.append(rejected_labels_masked)

        return {
            "chosen_ids": torch.stack(chosen_ids),
            "chosen_mask": torch.stack(chosen_mask),
            "chosen_labels": torch.stack(chosen_labels),
            "rejected_ids": torch.stack(rejected_ids),
            "rejected_mask": torch.stack(rejected_mask),
            "rejected_labels": torch.stack(rejected_labels),
            "property_labels": property_labels,
        }


def corrected_dpo_loss(model, reference_model,
                        chosen_ids, chosen_mask, chosen_labels,
                        rejected_ids, rejected_mask, rejected_labels,
                        property_labels):

    def get_log_probs(model_to_use, input_ids, attention_mask, labels):
        if model_to_use == reference_model:
            with torch.no_grad():
                outputs = model_to_use(input_ids=input_ids, attention_mask=attention_mask)
        else:
            outputs = model_to_use(input_ids=input_ids, attention_mask=attention_mask)

        logits = outputs.logits

        # Shift for next token prediction
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        log_probs = F.log_softmax(shift_logits, dim=-1)

        batch_size, seq_len = shift_labels.shape
        flat_log_probs = log_probs.view(-1, log_probs.size(-1))
        flat_labels = shift_labels.view(-1)

        # Valid mask: real tokens only
        valid_mask = (flat_labels != -100) & (flat_labels >= 0) & (flat_labels < flat_log_probs.size(-1))

        # Replace invalid with 0 before gather
        safe_labels = flat_labels.clone()
        safe_labels[~valid_mask] = 0

        gathered = flat_log_probs.gather(1, safe_labels.unsqueeze(-1)).squeeze(-1)
        target_log_probs = gathered.view(batch_size, seq_len)

        # Apply mask
        valid_mask_2d = valid_mask.view(batch_size, seq_len)
        masked_log_probs = target_log_probs * valid_mask_2d.float()

        # Sum and then divide by length for normalization
        sequence_log_probs = masked_log_probs.sum(dim=1)
        sequence_lengths = valid_mask_2d.sum(dim=1).clamp(min=1)
        avg_log_probs = sequence_log_probs / sequence_lengths
        
        return avg_log_probs

    # Get log probs
    logp_chosen = get_log_probs(model, chosen_ids, chosen_mask, chosen_labels)
    logp_rejected = get_log_probs(model, rejected_ids, rejected_mask, rejected_labels)
    logp_chosen_ref = get_log_probs(reference_model, chosen_ids, chosen_mask, chosen_labels)
    logp_rejected_ref = get_log_probs(reference_model, rejected_ids, rejected_mask, rejected_labels)

    # Ratios
    pi_logratios = logp_chosen - logp_rejected
    ref_logratios = logp_chosen_ref - logp_rejected_ref

    beta_tensor = torch.tensor([BETA_MAP[prop] for prop in property_labels],
                               device=chosen_ids.device, dtype=torch.float32)

    logits = beta_tensor * (pi_logratios - ref_logratios)
    loss = -F.logsigmoid(logits).mean()

    with torch.no_grad():
        accuracy = (logits > 0).float().mean()

    return loss, {
        'accuracy': accuracy.item(),
        'avg_logit': logits.mean().item()
    }


# Load data
df = pd.read_csv(CSV_FILE)
val_size = int(len(df) * VAL_SPLIT)
train_df = df.iloc[:-val_size]
val_df = df.iloc[-val_size:]

train_dataset = CorrectedDPODataset(train_df, max_samples=1000)
val_dataset = CorrectedDPODataset(val_df, max_samples=200)

# Training setup
optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
os.makedirs("corrected_dpo_model", exist_ok=True)

best_val_loss = float("inf")
patience_counter = 0
global_step = 0

print(f"\n Training started...")
print(f"Betas: {BETA_MAP}")

for epoch in range(EPOCHS):
    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    for step in range(100):
        global_step += 1

        batch = train_dataset.sample_batch(BATCH_SIZES)

        chosen_ids = batch["chosen_ids"].to(DEVICE)
        chosen_mask = batch["chosen_mask"].to(DEVICE)
        chosen_labels = batch["chosen_labels"].to(DEVICE)
        rejected_ids = batch["rejected_ids"].to(DEVICE)
        rejected_mask = batch["rejected_mask"].to(DEVICE)
        rejected_labels = batch["rejected_labels"].to(DEVICE)

        # Forward + backward
        loss, metrics = corrected_dpo_loss(
            model, reference_model,
            chosen_ids, chosen_mask, chosen_labels,
            rejected_ids, rejected_mask, rejected_labels,
            batch["property_labels"]
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if global_step % 10 == 0:
            print(f"Step {global_step:3d} | Loss: {loss.item():.4f} | Acc: {metrics['accuracy']:.3f}")

        # Validation
        if global_step % VALIDATION_EVERY_N_STEPS == 0:
            model.eval()
            val_losses = []
            val_accs = []

            with torch.no_grad():
                for _ in range(5):
                    val_batch = val_dataset.sample_batch(BATCH_SIZES)
                    val_loss, val_metrics = corrected_dpo_loss(
                        model, reference_model,
                        val_batch["chosen_ids"].to(DEVICE),
                        val_batch["chosen_mask"].to(DEVICE),
                        val_batch["chosen_labels"].to(DEVICE),
                        val_batch["rejected_ids"].to(DEVICE),
                        val_batch["rejected_mask"].to(DEVICE),
                        val_batch["rejected_labels"].to(DEVICE),
                        val_batch["property_labels"]
                    )
                    val_losses.append(val_loss.item())
                    val_accs.append(val_metrics['accuracy'])

            avg_val_loss = sum(val_losses) / len(val_losses)
            avg_val_acc = sum(val_accs) / len(val_accs)
            print(f"Validation Loss: {avg_val_loss:.4f} | Validation Acc: {avg_val_acc:.3f}")

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                save_path = f"corrected_dpo_model/step_{global_step}"
                model.save_pretrained(save_path)
                tokenizer.save_pretrained(save_path)
                print(f"Best model saved!")
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    print("Early stopping!")
                    break

            model.train()

        if patience_counter >= PATIENCE:
            break

    if patience_counter >= PATIENCE:
        break

print(f"\n Training Complete! Best val loss: {best_val_loss:.4f}")