import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import random

# --- Config ---
MODEL_PATH = "path/step_X"   # replace with your checkpoint
NUM_SEQUENCES = 1000
BATCH_SIZE = 5
MAX_NEW_TOKENS = 12
TOP_K = 50
TOP_P = 0.95
TEMPERATURE = 1.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Load tokenizer and model ---
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH).to(DEVICE).eval()

# --- Multi-objective prompts ---
PROMPT_TEMPLATES = [
    # --- Single-objective ---
    # "<AMP>",
    # "<SOLUBLE>",
    # "<NONTOXIC>",
    # "<STABLE>",

    # --- Pairwise combinations ---
    # "<AMP> <SOLUBLE>",
    # "<AMP> <NONTOXIC>",
    # "<AMP> <STABLE>",
    # "<SOLUBLE> <NONTOXIC>",
    # "<SOLUBLE> <STABLE>",
    # "<NONTOXIC> <STABLE>",

    # --- Three-way combinations ---
    # "<AMP> <SOLUBLE> <NONTOXIC>",
    # "<AMP> <SOLUBLE> <STABLE>",
    # "<AMP> <NONTOXIC> <STABLE>",

    # --- Full multi-objective ---
    "<AMP> <SOLUBLE> <NONTOXIC> <STABLE>",
]

def generate_multiobjective_sequences(n=NUM_SEQUENCES, batch_size=BATCH_SIZE):
    sequences = []
    while len(sequences) < n:
        prompt = random.choice(PROMPT_TEMPLATES)
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(DEVICE)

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

        for output in outputs:
            decoded = tokenizer.decode(output, skip_special_tokens=True)
            seq = decoded.replace(prompt, "").strip()
            seq = ''.join(filter(str.isalpha, seq))  # keep only amino acids
            
            if 5 < len(seq) <= 50 and "X" not in seq:
                sequences.append(seq)
                print(seq)
                

    # Save to FASTA
    fasta_lines = []
    for i, seq in enumerate(sequences):
        fasta_lines.append(f">sequence_{i+1}")
        fasta_lines.append(seq)

    with open("generated_all.fasta", "w") as f:
        f.write("\n".join(fasta_lines))

    print(f"Generated {len(sequences)} sequences with tag prompts and saved to FASTA.")


if __name__ == "__main__":
    generate_multiobjective_sequences()