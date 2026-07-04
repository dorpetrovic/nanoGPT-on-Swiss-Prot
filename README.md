# Protein Language Model - nanoGPT on UniProt Swiss-Prot

Character-level GPT transformer trained on ~570k protein sequences from UniProt Swiss-Prot dataset. 

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Project Structure](#2-project-structure)
3. [Dataset](#3-dataset)
4. [Model Architecture](#4-model-architecture)
5. [Training](#5-training)
6. [Usage](#6-usage)
7. [Results](#7-results)
8. [References](#8-references)

## 1. Project Overview

>**Disclaimer:** This project is not intended to be a state-of-the-art protein language model. It is a from-scratch implementation of a decoder-only transformer (nanoGPT architecture) applied to biological sequence data, built to demonstrate first-principles understanding of the transformer architecture — self-attention, multi-head attention, feedforward layers, residual connections, and layer normalisation.

This project reimplements Karpathy's nanoGPT from scratch and trains it on the UniProt Swiss-Prot protein sequence database. The point is not to generate perfect protein sequences, but rather to show that the same architecture that learns language can also learn biology, and to build the foundational understanding needed to work with protein foundation models. 
The model generates novel protein sequences given a seed amino acid (`M` by default, since Methionine is the universal start codon in real proteins).

## 2. Project Structure

The project is structured as follows:

``` bash
nanoGPT/
├── data/
│   ├── uniprot_sprot.fasta     raw UniProt Swiss-Prot download
│   └── proteins.txt            processed sequences separated by |
├── outputs/
│   └── checkpoints/
│       └── best.pth            best model weights
├── logs/
│   └── loss_curve.png          training and validation loss curve
├── config.py                   all hyperparameters
├── prepare_data.py             FASTA parsing, tokenisation, data pipeline
├── model.py                    GPT architecture from scratch
├── train.py                    training loop with evaluation
├── generate.py                 load checkpoint and inference
└── README.md
└── requirements.txt        
```

## 3. Dataset

[UniProt - Swiss Prot](https://www.uniprot.org/help/uniprotkb) is a manually annotated and reviewed protein sequence database.

**Download**

The data can be downloaded form the following link 
[https://www.uniprot.org/uniprotkb?facets=reviewed%3Atrue&query=*]
-> Download -> FASTA(canonical) -> Compressed: Yes

Or via command line:

```bash
wget https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz
gunzip uniprot_sprot.fasta.gz
```
The dataset is in FASTA format and consists of ~560414 sequences of proteins, having roughly 200M amino acids. 

**FASTA format**
```bash
>sp|P00533|EGFR_HUMAN Epidermal growth factor receptor OS=Homo sapiens
MRPSGTAGAALLALLAALCPASRALEEKKVCQGTSNKLTQLGTFEDHFLSLQRMFNN...
```
Each protein has a header line starting with ```>``` followed by sequence lines. 
The parser removes the header and joins all the sequences together, separated only by ```|```.

Each amino acid is represented by a letter
| Token | Amino Acid |
|---|---|
| A | Alanine |
| C | Cysteine |
| D | Aspartate |
| E | Glutamate |
| F | Phenylalanine |
| G | Glycine |
| H | Histidine |
| I | Isoleucine |
| K | Lysine |
| L | Leucine |
| M | Methionine |
| N | Asparagine |
| P | Proline |
| Q | Glutamine |
| R | Arginine |
| S | Serine |
| T | Threonine |
| V | Valine |
| W | Tryptophan |
| Y | Tyrosine |
| \| | protein boundry |

This makes a 21-token vocabulary (20 standard AA + | separator)

## 4. Model Architecture

The model architecture is based on Karpathy's nanoGPT decoder-only transformer for next-token prediction. 
It consists of a transformer-based architecture with the following components:

**Input Token Indices:**
```bash
Token indices (B,T):
    Token Embedding (VOCAB_SIZE->N_EMBED)
        +
    Position Embedding (BLOCK_SIZE->N_EMBED)
```
**Transformer Block:**
```bash
N_LAYER x Block:
    LayerNorm
    MultiHeadAttention (N_HEADS parallel heads)
        SelfAttention: softmax(Q @ K.T/sqrt(head_size)) @ V + residual
    LayerNorm
    FeedForward: Linear(N_EMBED -> 4xN_EMBED) -> ReLU -> Lineaer(4xN_EMBED->N_EMBED) + residual
LayerNorm
Linear (N_EMBED->vocab_size)
Logits(B,T,vocab_size)
```
**Hyperparameters:**

| Parameter | Value
|---|---|
| vocab_size | 21 |
| N_EMBED | 384 |
| N_HEADS | 6 |
| N_LAYERS | 6 |
| BLOCK_SIZE | 512 |
| BATCH SIZE | 64 |
| DROPOUT | 0.2 |
| Total parameters | ~10M |

**Key design choices:**
- **Pre-LayerNorm:** (GPT-2 style) is applied before each sub-layer for training stability
- **Causal masking:** means that each token can only attend to previous tokens
- **Learned position embeddings:** model learns positional representations from data
- **Block size=512:** is chosen to cover the mean protein length ~370 amino acids, allowing the model to see most protein in their entirety within one context window
- **Decoder-only:** no encoder, identical to GPT architecture

## 5. Training

Setup:

| Parameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning Rate | 1e-3 |
| LR schedule | None |
| Gradient clipping | max_norm = 1.0 |
| Batch Size | 64 |
| Block Size | 512 |
| Max iterations | 15 000 |
| Best checkpoint at steps | 9000 |
| Eval every | 500 steps |
| Eval batches | 50 |
| Data split | 90% train/ 10 % val |
| Loss function | Cross entropy |
| Hardware | Nvidia RTX 4090 |
| Training time | ~50 min |

Random baseline: ln(21) = 3.044 (uniform distribution over 21 tokens)

## 6. Usage

**1. Install Dependencies:**
```bash
pip install -r requirements.txt
```

**2. Data preprocessing:**
```bash
python prepare_data.py
```
**3. Train:**
```bash
python train.py
```
**4. Inference (generate proteins):** 
```bash
# Default: seed='M', length=200
python generate.py
 
# Custom seed:
python generate.py MKLVFF
 
# Custom seed and length:
python generate.py M 500
```

## 7. Results

### Loss curve

![Loss curve](logs/loss_curve.png)

### Metrics 

| Metric | Value |
|---|---|
| Random baseline - ln(21) | 3.044 |
| Initial loss (step 0) | 3.20 |
| Best validation loss (step 9000)| 2.58 |
| Train loss at best checkpoint | 2.44 |
| Final train loss (15K steps) | 2.35 |
| Train/val gap at best checkpoint | 0.14 |

The model reduced uncertainty from 21 equally likely tokens (random baseline) to ~13 effective choices per position (e^2.58), showing real statistical learning of protein sequences.
Validation loss converged at step 9000 and did not improve further.

### Experiment Summary

The model was trained across multiple configurations before arriving at the final result. Early runs used block_size=256. Adding gradient clipping and cosine LR decay reduced the train/val gap significantly but val loss remained stuck at ~2.75 
regardless of model size or number of training steps - including runs up to 50,000 steps with larger architectures (8 layers, 512-dim embedding).

The breakthrough came from increasing block_size from 256 to 512, chosen to match the mean protein length of ~370 amino acids in the dataset. This allowed the model to see most proteins in their entirety within one context window, dropping val loss from 2.75 to 2.58.

### Generated sequence example(seed - M, length - 500)
```bash
MSYSGERLALLRGAPREVALYDEPSLEVLGELVQRFVALKAEA|MDAQLYPRLARKRFHQEQLPRWAGLLTRLLDFDEESLEQRLLREELTQIIKEHWTSPGHLVELELPELERLRRLVEEALPGVLEGLSFLYLYEGRQLKGMKLLTPQNVLAPGITVTAGSGGASLQAAVLSACEQQYEELQKQARALADHWDNDGLQAELQYLLRCFDIANMPVNDRKILCSLHIIDANTIRLHGVLLTVGPEKLEVTLASHLAAAGEKVETLFTMTPFKQNLLD|MSVIPELHPRLARKLFLEEALGQRLVEEVLRKELTSIIKERWASPAHLIELELPPLEGLRQGLAQIVVVDCLEQRANGLADHWDNDGLQAELTQIISQHLAEAYQELQKQAQALIGDRWCDPEGLLQGCLEALEEQARALIDHWDNDGLSDHLLERLLSPNFFSL|MDAQLYPRLARKKFHQEQLPRWAGLLTRLLDFDEESLEQRLLRHELAQRLLREDLT
```
**Basic checks:**
- 4 distinct protein sequences generated
- All 4 start with M
- Protein lengths: 43, 234, 165, 56 amino acids
- Only standard amino acids included
- `|` separator correctly used between sequences

For deeper validation, generated sequences can be submitted to
[BLAST](https://blast.ncbi.nlm.nih.gov/Blast.cgi?PAGE=Proteins) to check similarity against known proteins in Swiss-Prot.

### Conclusions:

- **Increasing block_size from 256 to 512 was the single most impactful change** . Val loss dropped from 2.75 to 2.58, driven by the model now seeing most proteins in their entirety
- Best val loss of 2.58 achieved at step 9,000, val loss did not improve in the remaining 6,000 steps.
- Model correctly learned the `|` separator
- All standard amino acids present
- Gradient clipping (max_norm=1.0) applied throughout training
- Generated sequences are statistically plausible but not guaranteed to fold into functional 3D structures
- Further improvement might require longer context (block_size=1024), subword tokenisation, or a larger model
- Train/val gap of 0.14 indicates mild overfitting. Adding cosine LR decay might reduce this

### Future Work:

- Use a larger context window (1024) to capture long-range dependencies (the 512 was chosed based on the mean length of the protein sequences in the dataset, which is 370)
- BLAST validation: check generated sequences against Swiss-Prot database
- ESMFold 3D structure prediction - visualise predicted 3D structure of generated sequences

## 8. References

- Karpathy, A. (2022). nanoGPT. https://github.com/karpathy/nanoGPT
- Karpathy, A. (2023). Let's build GPT: from scratch, in code, spelled out. https://www.youtube.com/watch?v=kCc8FmEb1nY
- Vaswani, A. et al. (2017). Attention Is All You Need. https://arxiv.org/abs/1706.03762
- UniProt Consortium (2023). UniProt: the Universal Protein Database. https://www.uniprot.org