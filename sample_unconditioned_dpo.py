import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# --- Config ---
MODEL_PATH = "path/step_X"   # adjust path to your trained model
NUM_SEQUENCES = 1000
BATCH_SIZE = 5
MAX_NEW_TOKENS = 12
TOP_K = 50
TOP_P = 0.95
TEMPERATURE = 1.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Load tokenizer and model ---
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_PATH).to(DEVICE).eval()

# --- Sequence generation ---
def generate_sequences(n=NUM_SEQUENCES, batch_size=BATCH_SIZE, seed=" "):
    sequences = []

    while len(sequences) < n:
        # Encode seed ("" = empty start, or e.g. "M" if you want to force-start)
        input_ids = tokenizer(seed, return_tensors="pt").input_ids.to(DEVICE)

        outputs = model.generate(
            input_ids=input_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            top_k=TOP_K,
            top_p=TOP_P,
            temperature=TEMPERATURE,
            num_return_sequences=min(batch_size, n - len(sequences)),
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

        for out in outputs:
            decoded = tokenizer.decode(out, skip_special_tokens=True)
            seq = decoded.strip()
            # Keep only amino acid letters
            seq = ''.join([c for c in seq if c.isalpha()])
            if 5 < len(seq) <= 50 and "X" not in seq:
                print(seq)
                sequences.append(seq)

    # Save to FASTA
    out_file = "generated_dpo_plain.fasta"
    with open(out_file, "w") as f:
        for i, seq in enumerate(sequences):
            f.write(f">sequence_{i+1}\n{seq}\n")

    print(f"Generated {len(sequences)} peptides and saved to '{out_file}'")

if __name__ == "__main__":
    generate_sequences()