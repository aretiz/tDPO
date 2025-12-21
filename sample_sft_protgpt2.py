import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "sft_model" # replace with your checkpoint
NUM_SEQUENCES = 1000
BATCH_SIZE = 16
MAX_NEW_TOKENS = 50
TOP_K = 50
TOP_P = 0.95
TEMPERATURE = 1.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

AA_ALPHABET = set("ACDEFGHIKLMNPQRSTVWY")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_PATH).to(DEVICE).eval()

def clean_amino_acids(s):
    s = s.upper()
    return "".join(c for c in s if c in AA_ALPHABET)

@torch.no_grad()
def sample_sft(n=NUM_SEQUENCES):
    sequences = set()
    attempts = 0
    MAX_ATTEMPTS = 20000

    input_ids = tokenizer("", return_tensors="pt").input_ids.to(DEVICE)

    while len(sequences) < n and attempts < MAX_ATTEMPTS:
        attempts += BATCH_SIZE

        outputs = model.generate(
            input_ids=input_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            top_k=TOP_K,
            top_p=TOP_P,
            temperature=TEMPERATURE,
            num_return_sequences=BATCH_SIZE,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

        for out in outputs:
            decoded = tokenizer.decode(out, skip_special_tokens=True)
            seq = clean_amino_acids(decoded)

            if 5 < len(seq) <= 50:
                sequences.add(seq)

        if len(sequences) % 100 == 0 and len(sequences) > 0:
            print(f"Collected {len(sequences)} sequences")

    sequences = list(sequences)[:n]

    with open("generated_sft_sequences.fasta", "w") as f:
        for i, seq in enumerate(sequences, 1):
            f.write(f">sequence_{i}\n{seq}\n")

    print(f"Saved {len(sequences)} sequences")

if __name__ == "__main__":
    sample_sft()
