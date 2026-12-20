#### INFORMATION ####
# This function and embeddings.ipynb is intended to be run on a google colab notebook. It is generally much faster with
# a GPU

import torch
import numpy as np
import pandas as pd
import tqdm
from fsspec.implementations import data
from sympy.codegen.ast import continue_
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModel
import time
import os
from pathlib import Path
import math

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

print(ROOT)
print(os.path.isdir(ROOT / "embeddings"))


if os.path.isdir("embeddings"):
    pass
else:
    os.mkdir(ROOT / "embeddings")

EMBEDDINGS = ROOT / "embeddings/"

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

def sequence_embeddings(data, batch_size, batch_number=0):

    # Make dataframe columns
    embedding_list = [f"embedding_{i}" for i in range(1, 641)]

    embedding_list[0] = "protein_id"

    embeddings_df = pd.DataFrame(columns=embedding_list)

    num_iterations = math.floor(data.shape[0] / batch_size)

    overall_start = round(time.time(), 2)

    batch_start_i = 0


    pbar = tqdm.tqdm(
        range(batch_number, num_iterations),
        position=0,
        leave=True
    )

    for i in pbar:

        batch_end_i = batch_start_i + (batch_size - 1)

        pbar.set_description(f"Batch {i}")

        if ((data.shape[0] - batch_start_i) < batch_size):
            protein_ids_list = list(data.loc[batch_start_i:, "protein_id"])
            sequences_list = list(data.loc[batch_start_i:, "sequence"])
        else:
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

        # Inputs need to be moved to same device as model
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Go through each batch in the data loader with a progress bar
        # for i, batch in enumerate(tqdm.tqdm(dataloader, desc="Generating embeddings", unit="batches")):

        # Get the embeddings using inference mode
        with torch.inference_mode():

            input_ids = inputs["input_ids"]
            attention_mask = inputs["attention_mask"]
            special_tokens_mask = inputs["special_tokens_mask"]

            # Move input ids and attention mask to GPU if needed
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            special_tokens_mask = special_tokens_mask.to(device)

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

        embeddings_df[protein_ids_list[i]] = batch_embeddings.squeeze()

        # np.savez(file=EMBEDDINGS / f"embeddings_batch_{i}.npz",
        #          protein_ids=protein_ids_list,
        #          embeddings=batch_embeddings)

        batch_start_i += batch_size

        print("Cleaning up cache...")
        # Clean up
        del outputs
        del embeddings

        torch.cuda.empty_cache()


    overall_end = round(time.time(), 2)

    print(f"Overall time: {round((overall_end -overall_start),2)}")

    merged_df = pd.merge(data, embeddings_df,
                         on='protein_id',
                         how='left')

    return merged_df