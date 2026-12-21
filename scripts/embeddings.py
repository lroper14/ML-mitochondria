#### INFORMATION ####
# This function and embeddings.ipynb is intended to be run on a google colab notebook. It is generally much faster with
# a GPU

import torch
import numpy as np
import pandas as pd
import tqdm
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModel
import time
import os
from pathlib import Path

# Set file paths
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# Basically makes the embeddings directory if that doesn't
# exist
if os.path.isdir("embeddings"):
    pass
else:
    os.mkdir(ROOT / "embeddings")

# Set the embeddings directory
EMBEDDINGS = ROOT / "embeddings/"

# Set the device to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Set the ESM-2 model to use
model_name = "facebook/esm2_t30_150M_UR50D"

# Set tokenizer and model functions from ESM
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

# Set it to eval so it doesn't train new weights and to whatever device
model.eval()
model = model.to(device)

def sequence_embeddings(data,
                        protein_number=0,
                        checkpoint=100):

    # Set the checkpoint so that the files are listed nicely
    n_checkpoints = 1

    # Make dataframe columns
    embedding_list = ["protein_id"] + [f"embedding_{i}" for i in range(1, 641)]

    # List of lists that will eventually become the dataframe containing the embeddings
    dataframe_list = []

    # Set a start point because I want to know how long it takes
    overall_start = round(time.time(), 2)

    # Make a tuple of sequences and protein IDs
    sequences_list = tuple(data.loc[:,'sequence'])
    protein_ids_list = tuple(data.loc[:,'protein_id'])

    # Progress bar to be iterated through
    pbar = tqdm.tqdm(
        sequences_list[protein_number:],
        position=0,
        leave=True
    )

    # Iterate through all sequences
    for i, sequence in enumerate(pbar):

        pbar.set_description(f"Sequence {i+1}")

        # Get the token mask for the sequence
        inputs = tokenizer(sequence,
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

        # Get the embeddings using inference mode
        with torch.inference_mode():

            # Get the input IDs, attention mask and special tokens mask
            input_ids = inputs["input_ids"]
            attention_mask = inputs["attention_mask"]
            special_tokens_mask = inputs["special_tokens_mask"]

            # Move input ids and attention mask to GPU if needed
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            special_tokens_mask = special_tokens_mask.to(device)

            # Produce the embedding outputs from the model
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

        # Moves the embeddings to the cpu then converts to a numpy array
        protein_embeddings = protein_embeddings.cpu().numpy()

        # Add the embeddings to the dataframe list then insert the protein ID at the start
        dataframe_list.append(list(protein_embeddings.squeeze()))
        dataframe_list[i].insert(0, protein_ids_list[i])

        # Write out checkpoint for whatever checkpoint number is
        if ((i+1) % checkpoint) == 0 and (i != 0):
            tqdm.tqdm.write(f"Reached protein {i + 1}, writing out checkpoint...")

            embeddings_df = pd.DataFrame(dataframe_list,
                                         columns=embedding_list)

            embeddings_df.to_csv(EMBEDDINGS / f"embeddings_checkpoint_{n_checkpoints}.csv",
                                 index=False)

            n_checkpoints += 1

        # Clean up
        del outputs
        del embeddings

        # Empty cache
        torch.cuda.empty_cache()


    # Create the entire data frame from the list
    embeddings_df = pd.DataFrame(dataframe_list,
                                 columns=embedding_list)

    # Get time taken
    overall_end = round(time.time(), 2)
    print(f"Overall time: {round((overall_end -overall_start),2)}s")

    # Merge the embeddings dataframe with the original dataframe entered
    merged_df = pd.merge(data, embeddings_df,
                         on='protein_id',
                         how='left')

    return merged_df