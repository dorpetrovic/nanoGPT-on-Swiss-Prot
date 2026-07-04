from pathlib import Path
import os, sys
import torch

from config import BLOCK_SIZE, BATCH_SIZE

DIR_PATH = Path(__file__).resolve().parent

DATA_DIR = DIR_PATH / 'data'


# Parse dataset
def parse_fasta(filepath):

    """
        Parse the original FASTA protein dataset, removing the header data
        and only keepin the protein sequences

        Args:
            filepath: path to the FASTA file
        
        Return:
            sequences: list of protein sequences (strings) with only standard amino acids

    """

    standard_aa = set('ACDEFGHIKLMNPQRSTVWY')
    sequences   = []
    current_seq = []

    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                # New protein — save previous one
                if current_seq:
                    seq = ''.join(current_seq)
                    # Only keep sequences with standard amino acids
                    #if all(c in standard_aa for c in seq) and len(seq) >= 50 and len(seq) <=1024:
                    if all(c in standard_aa for c in seq) and len(seq) >= 50:
                        sequences.append(seq)
                current_seq = []  # reset for new protein
            else:
                current_seq.append(line)  # accumulate sequence lines

    # Don't forget last protein
    if current_seq:
        seq = ''.join(current_seq)
        if all(c in standard_aa for c in seq):
            sequences.append(seq)

    return sequences

# Make a clean file to store the data
def make_data_file(fasta_path, out_path):
    """
        Create a clean text file containing only the protein sequences
        Args:
            fasta_path: path to the original FASTA file
            out_path: path to the output text file
    """
    seqs = parse_fasta(fasta_path)
    
    with open(out_path,'w') as f:
        for i, seq in enumerate(seqs):
            f.write(seq)
            if i<len(seqs) -1:
                f.write('|')


def build_vocab(text_path):

    """
        Builds the dataset vocabulary, and generates the tokenizenizer (encode, decode)
        Args:
            text_path: path to the text file containing the protein sequences
        Return:
            encode: function to convert a string to a list of integers (tokenization)
            decode: function to convert a list of integers back to a string (detokenization)
            vocab_size: number of unique characters in the proteins dataset
            text: full proteins text
        """
    
    with open(text_path,'r') as f:
        text = f.read()

    vocab = sorted(set(text))
    vocab_size = len(vocab)
    
    aatoi = {s:i for i,s in enumerate(vocab)}
    itoaa = {i:s for i,s in enumerate(vocab)}


    encode = lambda s: [aatoi[c] for c in s]
    decode = lambda l: ''.join([itoaa[i] for i in l])

    return encode, decode, vocab_size, text

def load_data(text_path, train_data_size=0.9):
    """
        Load the protein dataset, and split it into training and validation sets
        Args: 
            text_path: path to the text file containing the protein sequences
            train_data_size: fraction of data to use for training (default: 0.9)
        Return:
            train_data: training data tensor
            val_data: validation data tensor
    """

    encode, decode, vocab_size, text = build_vocab(text_path)
    encoded_data = encode(text)

    data = torch.tensor(encoded_data, dtype=torch.long)
    n = int(train_data_size*len(data))
    
    train_data = data[:n]
    val_data = data[n:]

    return train_data, val_data, encode, decode, vocab_size

def get_batch(split, train_data, val_data, block_size = BLOCK_SIZE, batch_size = BATCH_SIZE):
    """
        Generate a batch of data for training or validation
        Args:
            split: 'train' or 'val' to indicate which dataset to use
            train_data: training data tensor
            val_data: validation data tensor
            block_size: length of each sequence in the batch (default: BLOCK_SIZE)
            batch_size: number of sequences in the batch (default: BATCH_SIZE)
        Return:
            x: input tensor of shape (batch_size, block_size)
            y: target tensor of shape (batch_size, block_size)
    """

    data = train_data if split=="train" else val_data
    ix = torch.randint(len(data)-block_size,(batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x,y

if __name__== '__main__':
    fasta_path = DATA_DIR / 'proteins.fasta'
    out_path = DATA_DIR / 'proteins.txt'
    make_data_file(fasta_path, out_path)