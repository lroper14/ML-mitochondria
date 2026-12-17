import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import requests
import time
from Bio.SeqUtils.ProtParam import ProteinAnalysis

# Set the root and data directories
ROOT = Path.cwd().parent
DATA = ROOT / "data"

def protein_stats(dataframe, show_errors = False):

    results = []

    for index, row in dataframe.iterrows():

        protein_id = row['protein_id']
        sequence = row['sequence']

        # Perform protein analysis
        protein = ProteinAnalysis(sequence)

        # Amino acid percentages
        stats = protein.amino_acids_percent

        # Add protein id
        stats['protein_id'] = protein_id

        # Aromaticity
        stats['aromaticity'] = protein.aromaticity()

        # Basically there are some sequences that contain an amino acid
        # code 'X' within the sequence (not indicating a stop codon)
        # These will be entered as NaN
        try:
            stats['molecular_weight'] = protein.molecular_weight()
        except Exception as e:
            error = type(e).__name__
            error_message = str(e)
            if show_errors:
                print(f"Error for protein ID: {protein_id} when getting molecular weight")
                print(error, error_message)
                print()

            stats['molecular_weight'] = np.nan

        # There are some non-standard amino acids such as selenocysteine
        # (U) and Pyrrolysine (O) so this will be entered as NaN
        try:
            stats['instability'] = protein.instability_index()
            stats['mean_flexibility'] = np.mean(protein.flexibility())

            # Calculates overall hydrophobicity. +ve is hydrophobic
            # -ve is hydrophillic
            stats['gravy'] = protein.gravy()
        except Exception as e:
            error = type(e).__name__
            error_message = str(e)

            if show_errors:
                print(f"{protein_id} sequence contains amino acid \'U\' or \'O\', some stats will be entered as NaN")
                print(error, error_message)
                print()

            stats['instability'] = np.nan
            stats['gravy'] = np.nan

        helix, turn, sheet = protein.secondary_structure_fraction()

        stats['helix'] = helix
        stats['turn'] = turn
        stats['sheet'] = sheet

        results.append(stats)

    print(stats)

    results_df = pd.DataFrame(results)

    merged_df = pd.merge(dataframe, results_df,
             on='protein_id',
             how='left')

    return merged_df