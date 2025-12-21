# Multi-Objective Peptide Design via Token-Aligned Preference Optimization

This repository provides code for protein sequence generation using ProtGPT2 under three training regimes:

- Supervised Fine-Tuning (SFT)
- Unconditioned Direct Preference Optimization (DPO)
- Token-Aligned (Token-Conditioned) Multi-Objective DPO (tDPO)

The focus is on antimicrobial peptides (AMPs) and related properties: non-toxicity, stability, and solubility.

---

## Repository Structure

### Training
- `sft_protgpt2.py`  
  Supervised fine-tuning on peptide sequences only. No prompts, no conditioning.

- `unconditioned_dpo.py`  
  DPO training on positive/negative peptide pairs per property, without conditioning.

- `token_conditioned_dpo.py`  
  Token-aligned DPO using explicit control tokens:
  `<AMP>`, `<NONTOXIC>`, `<STABLE>`, `<SOLUBLE>`.

### Sampling
- `sample_protgpt2.py` — Base ProtGPT2 sampling  
- `sample_sft_protgpt2.py` — Sampling from SFT model  
- `sample_unconditioned_dpo.py` — Sampling from unconditioned DPO  
- `sample_token_conditioned_dpo.py` — Conditional sampling with control tokens. Control tokens can be used individually or in combination to specify desired properties.
Examples include:
`<AMP>`,
`<AMP>` `<NONTOXIC>`,
`<AMP>` `<NONTOXIC>` `<STABLE>` `<SOLUBLE>`, etc.
---

## Datasets
- `dataset_sft.csv`  
  Used for SFT. Contains peptide sequences filtered for desired properties.

- `dataset.csv`  
  Used for DPO. Contains positive/negative peptide pairs per property
  (e.g., AMP vs Non-AMP, Stable vs Unstable).
