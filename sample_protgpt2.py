import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# --- Configuration ---
MODEL_PATH = "nferruz/ProtGPT2"
MAX_LENGTH = 55
NUM_SEQUENCES = 1000
BATCH_SIZE = 5
TOP_K = 50
TOP_P = 0.95
TEMPERATURE = 1.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Load model and tokenizer ---
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)
model.to(DEVICE)
model.eval()

# --- Peptide generation ---
def generate_fasta_sequences(n=NUM_SEQUENCES, batch_size=BATCH_SIZE):
    sequences = []

    # Empty prompt = unconditional sampling
    input_ids = tokenizer("", return_tensors="pt").input_ids.to(DEVICE)

    while len(sequences) < n:
        outputs = model.generate(
            input_ids=input_ids,
            max_length=MAX_LENGTH,
            do_sample=True,
            top_k=TOP_K,
            top_p=TOP_P,
            temperature=TEMPERATURE,
            num_return_sequences=min(batch_size, n - len(sequences)),
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

        for output in outputs:
            decoded = tokenizer.decode(output, skip_special_tokens=True)
            seq = ''.join(filter(str.isalpha, decoded))

            if 5 < len(seq) <= 50 and 'X' not in seq:
                sequences.append(seq)

    with open("generated_sequences_protgpt2_base.fasta", "w") as f:
        for i, seq in enumerate(sequences, start=1):
            f.write(f">sequence_{i}\n{seq}\n")

    print(f"Generated {len(sequences)} sequences.")

if __name__ == "__main__":
    generate_fasta_sequences()
