#### INFORMATION ####
# This function and embeddings.ipynb is intended to be run on a google colab notebook. It is generally much faster with
# a GPU

import torch
import numpy as np
import pandas as pd
import tqdm
from fsspec.implementations import data
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModel
import time
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
print(ROOT)
if os.path.isdir("embeddings") == False:
    os.mkdir(ROOT / "embeddings")

EMBEDDINGS = ROOT / "embeddings"


# Set the device to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model_name = "facebook/esm2_t30_150M_UR50D"

# Set tokenizer and model functions from ESM
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

# Set it to eval so it doesn't train new weights and to whatever device
model.eval()
model = model.to(device)

def sequence_embeddings(data, batch_size):

    overall_start = time.time()

    protein_ids_list = list(data["protein_id"])
    sequences_list = list(data["sequence"])

    # Making a protein dataset class so that I store the protein IDs at the end of the batch
    class ProteinDataset(torch.utils.data.Dataset):

        def __init__(self, protein_ids, inputs):
            self.protein_ids = protein_ids
            self.inputs = inputs

        def __len__(self):
            return (len(self.protein_ids))

        def __getitem__(self, idx):
            return {
                "protein_id": self.protein_ids[idx],
                "input_ids": self.inputs["input_ids"][idx],
                "attention_mask": self.inputs["attention_mask"][idx],
                "special_tokens_mask": self.inputs["special_tokens_mask"][idx]
            }

    print(f"Creating token masks...")
    # Get the token mask for the sequence
    inputs = tokenizer(sequences_list,
                       return_tensors="pt",
                       padding=True,
                       return_special_tokens_mask=True)

    # Create the dataloader to make the thing in batches
    dataset = ProteinDataset(protein_ids_list, inputs)

    print(f"Creating dataloader of batch size: {batch_size}...")
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False
    )

    # Inputs need to be moved to same device as model
    #inputs = {k: v.to(device) for k, v in inputs.items()}

    # Go through each batch in the data loader with a progress bar
    for i, batch in enumerate(tqdm.tqdm(dataloader, desc="Generating embeddings", unit="batches")):

        # Get the embeddings using inference mode
        with torch.inference_mode():

            batch_protein_ids = batch["protein_id"]

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            special_tokens_mask = batch["special_tokens_mask"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

        # Store embeddings
        embeddings = outputs.last_hidden_state

        # Create mask to remove the special tokens
        residue_mask = attention_mask.bool() & ~special_tokens_mask.bool()

        # Turn them into one dimensional vector
        mask = residue_mask.unsqueeze(-1)

        # Now multiply all the embeddings by the masks to negate special tokens
        masked_embeddings = embeddings * mask

        # Get the means of the embeddings for each protein
        protein_embeddings = masked_embeddings.sum(dim=1) / mask.sum(dim=1)

        batch_embeddings = protein_embeddings.cpu().numpy()

        np.savez(file=EMBEDDINGS/f"embeddings_batch_{i}.npz",
                 protein_ids=batch_protein_ids,
                 embeddings=batch_embeddings)

    overall_end = time.time()

