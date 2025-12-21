import torch
import pandas as pd
import random
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.optim import AdamW
import torch.nn.functional as F
from collections import defaultdict
import os

# --- Config ---
SFT_MODEL_PATH = "nferruz/ProtGPT2"
CSV_FILE = "dataset.csv"
MAX_LENGTH = 25
EPOCHS = 3
LR = 5e-5
PATIENCE = 10
VAL_SPLIT = 0.2
VALIDATION_EVERY_N_STEPS = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Improved Beta values
BETA_MAP = {
    "AMP": 1.5,
    "Non-Toxin": 0.8,
    "Stable": 1.0,
    "Soluble": 0.8
}

# Batch sizes
BATCH_SIZES = {
    "AMP": 4,
    "Non-Toxin": 4,
    "Stable": 4,
    "Soluble": 4
}

# --- Add prompt tokens ---
SPECIAL_TOKENS = ["<AMP>", "<NONTOXIC>", "<SOLUBLE>", "<STABLE>"]

print(f"Using device: {DEVICE}")
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(SFT_MODEL_PATH)

# Add special tokens BEFORE loading models
num_added = tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
print(f"Added {num_added} special tokens")
print(f"New vocab size: {len(tokenizer)}")

# Set pad token
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    print(f"Set pad_token to: {tokenizer.pad_token}")

# Verify special tokens are properly encoded
for token in SPECIAL_TOKENS:
    token_id = tokenizer.encode(token, add_special_tokens=False)[0]
    print(f"Token '{token}' -> ID: {token_id}")
    if token_id >= len(tokenizer):
        raise ValueError(f"Token ID {token_id} is out of bounds for vocab size {len(tokenizer)}")

print("Loading reference model...")
# Reference model (frozen)
reference_model = AutoModelForCausalLM.from_pretrained(SFT_MODEL_PATH)
reference_model.resize_token_embeddings(len(tokenizer))
reference_model.config.pad_token_id = tokenizer.pad_token_id
reference_model.to(DEVICE).eval()
for p in reference_model.parameters():
    p.requires_grad = False

print("Loading trainable model...")
# Trainable model
model = AutoModelForCausalLM.from_pretrained(SFT_MODEL_PATH)
model.resize_token_embeddings(len(tokenizer))
model.config.pad_token_id = tokenizer.pad_token_id
model.to(DEVICE)

print(f"Model vocab size: {model.config.vocab_size}")
print(f"Model embedding size: {model.get_input_embeddings().num_embeddings}")

# Property mappings
NEGATIVE_MAP = {
    "AMP": "Non-AMP",
    "Non-Toxin": "Toxin",
    "Stable": "Unstable",
    "Soluble": "Non-Soluble"
}

PROMPT_MAP = {
    "AMP": "<AMP>",
    "Non-Toxin": "<NONTOXIC>",
    "Stable": "<STABLE>",
    "Soluble": "<SOLUBLE>"
}

def validate_token_ids(input_ids, vocab_size, context=""):
    """Validate that all token IDs are within vocabulary bounds"""
    max_id = input_ids.max().item()
    min_id = input_ids.min().item()
    
    if max_id >= vocab_size:
        print(f"ERROR {context}: Max token ID {max_id} >= vocab_size {vocab_size}")
        print(f"Problematic tokens: {input_ids[input_ids >= vocab_size]}")
        return False
    if min_id < 0:
        print(f"ERROR {context}: Min token ID {min_id} < 0")
        return False
    return True

# --- Enhanced Dataset Class with better debugging ---
class StratifiedDPODataset:
    def __init__(self, df, max_samples=1000):
        self.data_by_property = {label: [] for label in NEGATIVE_MAP.keys()}
        self.stats = {}
        
        print("\nDataset Statistics:")
        for label in NEGATIVE_MAP.keys():
            pos_list = df[label].dropna().tolist()
            neg_list = df[NEGATIVE_MAP[label]].dropna().tolist()
            
            # Filter out empty sequences
            pos_list = [seq for seq in pos_list if seq and len(str(seq).strip()) > 0]
            neg_list = [seq for seq in neg_list if seq and len(str(seq).strip()) > 0]
            
            print(f"{label}: {len(pos_list)} positive, {len(neg_list)} negative samples")
            
            min_len = min(len(pos_list), len(neg_list), max_samples)
            self.stats[label] = min_len
            
            # Create pairs and validate
            for i in range(min_len):
                chosen = str(pos_list[i]).strip()
                rejected = str(neg_list[i]).strip()
                
                # Quick validation of sequences
                if len(chosen) == 0 or len(rejected) == 0:
                    continue
                    
                self.data_by_property[label].append((PROMPT_MAP[label], chosen, rejected))
            
            random.shuffle(self.data_by_property[label])
            print(f"  -> Using {len(self.data_by_property[label])} pairs")

    def sample_batch(self, batch_sizes):
        batch = []
        property_labels = []
        
        for label in NEGATIVE_MAP.keys():
            available_samples = len(self.data_by_property[label])
            requested_samples = batch_sizes[label]
            
            if available_samples == 0:
                print(f"WARNING: No samples available for {label}")
                continue
                
            if available_samples < requested_samples:
                samples = random.choices(self.data_by_property[label], k=requested_samples)
            else:
                samples = random.sample(self.data_by_property[label], requested_samples)
            
            batch.extend(samples)
            property_labels.extend([label] * len(samples))
        
        if len(batch) == 0:
            raise ValueError("No valid samples could be created")
        
        combined = list(zip(batch, property_labels))
        random.shuffle(combined)
        batch, property_labels = zip(*combined)
        
        return self._encode_batch(batch, property_labels)

    def _encode_batch(self, batch, property_labels):
        batch_dict = {"chosen_ids": [], "chosen_mask": [], "chosen_labels": [],
                      "rejected_ids": [], "rejected_mask": [], "rejected_labels": [],
                      "property_labels": property_labels}

        for prompt_tok, chosen, rejected in batch:
            def encode_sequence(seq):
                try:
                    # Create full text
                    full_text = f"{prompt_tok} {seq}"
                    
                    # Encode with proper settings
                    encoding = tokenizer(
                        full_text,
                        truncation=True,
                        max_length=MAX_LENGTH,
                        padding="max_length",
                        return_tensors="pt",
                        add_special_tokens=True  # This ensures proper handling
                    )
                    
                    input_ids = encoding["input_ids"].squeeze(0)  # Remove batch dim
                    attention_mask = encoding["attention_mask"].squeeze(0)
                    
                    # Validate token IDs
                    if not validate_token_ids(input_ids, len(tokenizer), f"encoding '{full_text[:50]}...'"):
                        # Fallback: clamp invalid tokens
                        input_ids = torch.clamp(input_ids, 0, len(tokenizer) - 1)
                    
                    # Create labels with proper masking
                    labels = input_ids.clone()
                    
                    # Find where the sequence starts (after prompt)
                    prompt_encoding = tokenizer(prompt_tok, add_special_tokens=False, return_tensors="pt")
                    prompt_length = prompt_encoding["input_ids"].size(1)
                    
                    # Mask prompt tokens and padding
                    labels[:prompt_length] = -100
                    labels[attention_mask == 0] = -100
                    
                    return input_ids, attention_mask, labels
                    
                except Exception as e:
                    print(f"Error encoding sequence: {e}")
                    print(f"Prompt: '{prompt_tok}', Seq: '{seq[:50]}...'")
                    raise

            chosen_ids, chosen_mask, chosen_labels = encode_sequence(chosen)
            rejected_ids, rejected_mask, rejected_labels = encode_sequence(rejected)

            batch_dict["chosen_ids"].append(chosen_ids)
            batch_dict["chosen_mask"].append(chosen_mask)
            batch_dict["chosen_labels"].append(chosen_labels)

            batch_dict["rejected_ids"].append(rejected_ids)
            batch_dict["rejected_mask"].append(rejected_mask)
            batch_dict["rejected_labels"].append(rejected_labels)

        # Stack tensors
        for key in ["chosen_ids", "chosen_mask", "chosen_labels", 
                   "rejected_ids", "rejected_mask", "rejected_labels"]:
            batch_dict[key] = torch.stack(batch_dict[key])

        return batch_dict

# --- Fixed DPO loss function ---
def dpo_loss_with_reference_per_property(model, reference_model,
                                         chosen_ids, chosen_mask, chosen_labels,
                                         rejected_ids, rejected_mask, rejected_labels,
                                         property_labels):
    
    # Validate all inputs
    vocab_size = len(tokenizer)
    for name, tensor in [("chosen_ids", chosen_ids), ("rejected_ids", rejected_ids)]:
        if not validate_token_ids(tensor, vocab_size, name):
            print(f"Clamping invalid tokens in {name}")
            tensor = torch.clamp(tensor, 0, vocab_size - 1)
    
    def get_log_probs(model_to_use, input_ids, attention_mask, labels):
        try:
            # Ensure input_ids are valid
            input_ids = torch.clamp(input_ids, 0, vocab_size - 1)
            
            if model_to_use == reference_model:
                with torch.no_grad():
                    outputs = model_to_use(input_ids=input_ids, attention_mask=attention_mask)
            else:
                outputs = model_to_use(input_ids=input_ids, attention_mask=attention_mask)
            
            logits = outputs.logits
            
            # Check logits shape
            if logits.size(-1) != vocab_size:
                print(f"WARNING: Logits size {logits.size(-1)} != vocab_size {vocab_size}")
            
            # Shift for next token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            # Ensure labels are valid
            shift_labels = torch.clamp(shift_labels, -100, vocab_size - 1)
            
            # Calculate log probabilities with numerical stability
            log_probs = F.log_softmax(shift_logits, dim=-1)
            
            # Create valid token mask
            valid_mask = (shift_labels >= 0) & (shift_labels < vocab_size)
            
            # Only gather for valid tokens
            valid_labels = torch.where(valid_mask, shift_labels, 0)  # Use 0 for invalid tokens
            target_log_probs = log_probs.gather(2, valid_labels.unsqueeze(-1)).squeeze(-1)
            
            # Apply mask
            masked_log_probs = target_log_probs * valid_mask.float()
            
            # Sum and normalize
            sequence_log_probs = masked_log_probs.sum(dim=1)
            sequence_lengths = valid_mask.sum(dim=1).clamp(min=1)
            avg_log_probs = sequence_log_probs / sequence_lengths.float()
            
            return avg_log_probs
            
        except Exception as e:
            print(f"Error in get_log_probs: {e}")
            print(f"Input IDs shape: {input_ids.shape}, range: [{input_ids.min()}, {input_ids.max()}]")
            print(f"Labels shape: {labels.shape}, range: [{labels.min()}, {labels.max()}]")
            raise

    # Calculate log probabilities
    logp_chosen = get_log_probs(model, chosen_ids, chosen_mask, chosen_labels)
    logp_rejected = get_log_probs(model, rejected_ids, rejected_mask, rejected_labels)
    logp_chosen_ref = get_log_probs(reference_model, chosen_ids, chosen_mask, chosen_labels)
    logp_rejected_ref = get_log_probs(reference_model, rejected_ids, rejected_mask, rejected_labels)

    # Calculate ratios
    pi_logratios = logp_chosen - logp_rejected
    ref_logratios = logp_chosen_ref - logp_rejected_ref

    # Apply betas
    beta_tensor = torch.tensor([BETA_MAP[prop] for prop in property_labels], 
                              device=chosen_ids.device, dtype=torch.float32)
    
    # DPO loss with stability check
    logits = beta_tensor * (pi_logratios - ref_logratios)
    loss = -F.logsigmoid(logits).mean()
    
    # Check for NaN/Inf
    if torch.isnan(loss) or torch.isinf(loss):
        print(f"WARNING: Invalid loss detected: {loss}")
        print(f"Pi ratios: {pi_logratios}")
        print(f"Ref ratios: {ref_logratios}")
        loss = torch.tensor(0.0, device=loss.device, requires_grad=True)
    
    metrics = {
        'pi_logratios': pi_logratios.mean().item(),
        'ref_logratios': ref_logratios.mean().item(),
        'chosen_logp': logp_chosen.mean().item(),
        'rejected_logp': logp_rejected.mean().item()
    }
    
    return loss, metrics

# --- Enhanced evaluation ---
def evaluate_model(model, val_dataset, num_batches=5):  # Reduced for stability
    model.eval()
    total_loss = 0
    property_counts = defaultdict(int)
    
    with torch.no_grad():
        for batch_idx in range(num_batches):
            try:
                batch = val_dataset.sample_batch(batch_sizes=BATCH_SIZES)
                
                chosen_ids = batch["chosen_ids"].to(DEVICE)
                chosen_mask = batch["chosen_mask"].to(DEVICE)
                chosen_labels = batch["chosen_labels"].to(DEVICE)
                rejected_ids = batch["rejected_ids"].to(DEVICE)
                rejected_mask = batch["rejected_mask"].to(DEVICE)
                rejected_labels = batch["rejected_labels"].to(DEVICE)

                loss, metrics = dpo_loss_with_reference_per_property(
                    model, reference_model,
                    chosen_ids, chosen_mask, chosen_labels,
                    rejected_ids, rejected_mask, rejected_labels,
                    batch["property_labels"]
                )
                
                if not (torch.isnan(loss) or torch.isinf(loss)):
                    total_loss += loss.item()
                
                for prop in batch["property_labels"]:
                    property_counts[prop] += 1
                    
            except Exception as e:
                print(f"Error in validation batch {batch_idx}: {e}")
                continue
    
    model.train()
    avg_loss = total_loss / max(num_batches, 1)
    
    return avg_loss, property_counts

# --- Load and prepare data ---
print(f"\nLoading data from {CSV_FILE}...")
df = pd.read_csv(CSV_FILE)
print(f"Loaded {len(df)} rows")

# Split data
val_size = int(len(df) * VAL_SPLIT)
train_df = df.iloc[:-val_size].reset_index(drop=True)
val_df = df.iloc[-val_size:].reset_index(drop=True)

print(f"Train size: {len(train_df)}, Validation size: {len(val_df)}")

# Create datasets
print("\nCreating training dataset...")
train_dataset = StratifiedDPODataset(train_df, max_samples=1000)

print("\nCreating validation dataset...")
val_dataset = StratifiedDPODataset(val_df, max_samples=200)

# Test a small batch first
print("\nTesting batch creation...")
try:
    test_batch = train_dataset.sample_batch({k: 1 for k in BATCH_SIZES.keys()})
    print("Batch creation successful")
    
    # Test forward pass
    print("Testing forward pass...")
    chosen_ids = test_batch["chosen_ids"].to(DEVICE)
    chosen_mask = test_batch["chosen_mask"].to(DEVICE)
    chosen_labels = test_batch["chosen_labels"].to(DEVICE)
    
    with torch.no_grad():
        test_output = model(input_ids=chosen_ids, attention_mask=chosen_mask)
        print(f"Forward pass successful. Logits shape: {test_output.logits.shape}")
        
except Exception as e:
    print(f"Error in testing: {e}")
    exit(1)

# Setup optimizer
optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)

# Create output directory
os.makedirs("dpo_model_best_conditional", exist_ok=True)

# --- Training loop ---
print(f"\nStarting training...")
best_val_loss = float("inf")
patience_counter = 0
global_step = 0
MAX_TRAINING_STEPS = 500

for epoch in range(EPOCHS):
    print(f"\n{'='*50}")
    print(f"Epoch {epoch + 1}/{EPOCHS}")
    print(f"{'='*50}")
    
    while global_step < MAX_TRAINING_STEPS and patience_counter < PATIENCE:
        global_step += 1
        
        try:
            batch = train_dataset.sample_batch(batch_sizes=BATCH_SIZES)
        except Exception as e:
            print(f"Error sampling batch: {e}")
            continue

        # Move to device
        chosen_ids = batch["chosen_ids"].to(DEVICE)
        chosen_mask = batch["chosen_mask"].to(DEVICE)
        chosen_labels = batch["chosen_labels"].to(DEVICE)
        rejected_ids = batch["rejected_ids"].to(DEVICE)
        rejected_mask = batch["rejected_mask"].to(DEVICE)
        rejected_labels = batch["rejected_labels"].to(DEVICE)

        try:
            # Forward pass
            loss, metrics = dpo_loss_with_reference_per_property(
                model, reference_model,
                chosen_ids, chosen_mask, chosen_labels,
                rejected_ids, rejected_mask, rejected_labels,
                batch["property_labels"]
            )

            # Skip if loss is invalid
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"Step {global_step}: Skipping invalid loss")
                continue

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # Logging
            if global_step % 5 == 0:
                print(f"Step {global_step:3d} | Loss: {loss.item():.4f}")

            # Validation
            if global_step % VALIDATION_EVERY_N_STEPS == 0:
                print(f"\n{'─'*20} Validation {'─'*20}")
                val_loss, prop_counts = evaluate_model(model, val_dataset, num_batches=5)
                print(f"Validation Loss: {val_loss:.4f}")

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    
                    save_path = f"dpo_model_best_conditional/step_{global_step}"
                    model.save_pretrained(save_path)
                    tokenizer.save_pretrained(save_path)
                    print(f"New best model saved!")
                else:
                    patience_counter += 1
                    print(f"No improvement. Patience: {patience_counter}/{PATIENCE}")

                if patience_counter >= PATIENCE:
                    print("Early stopping!")
                    break
                    
        except Exception as e:
            print(f"Error in step {global_step}: {e}")
            continue

    if patience_counter >= PATIENCE or global_step >= MAX_TRAINING_STEPS:
        break

print(f"\n Training Complete! Best val loss: {best_val_loss:.4f}")