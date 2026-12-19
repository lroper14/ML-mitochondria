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

    batch_start_i = 0
    batch_end_i = batch_start_i + (batch_size-1)

    protein_ids_list = list(data.loc[batch_start_i:batch_end_i,"protein_id"])
    sequences_list = list(data.loc[batch_start_i:batch_end_i,"sequence"])


    print(f"Creating token masks...")
    # Get the token mask for the sequence
    inputs = tokenizer(sequences_list,
                       return_tensors="pt",
                       padding=True,
                       return_special_tokens_mask=True)

    # Create the dataloader to make the thing in batches
    dataset = TensorDataset(
        inputs["input_ids"],
        inputs["attention_mask"],
        inputs["special_tokens_mask"]
    )

    print(f"Creating dataloader of batch size: {batch_size}...")
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False
    )

    # Inputs need to be moved to same device as model
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Go through each batch in the data loader with a progress bar
    for i, batch in enumerate(tqdm.tqdm(dataloader, desc="Generating embeddings", unit="batches")):

        # Get the embeddings using inference mode
        with torch.inference_mode():

            input_ids, attention_mask, special_tokens_mask = batch

            # Move input ids and attention mask to GPU if needed
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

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



    embeddings = protein_embeddings.cpu().numpy()



    overall_end = time.time()

    return protein_embeddings