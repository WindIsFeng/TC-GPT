import torch
import numpy as np
import pandas as pd 
from model import GPT
from tqdm import tqdm

# Genesis points (Typhoon Mangkhut 2018)
genesis_state = (-25, 2, 1010)
lat0, lon0 = 12.0, 169.2

# Get the device
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Put the model on the device
model = GPT().to(device)

# load model weights
model.load_state_dict(torch.load('./assets/TCGPT_03.pt', map_location=device))

# Evaluation mode
model.eval()

# Number of generated tracks
nt = 225

track_states_list = []
# Generate tracks originating at the same point
for i in tqdm(range(nt)):
    track = model.generate(genesis_state, temperature=1.0, top_k=None)
    for j in range(len(track)):
        track_row = [i, track[j][0], track[j][1], track[j][2]]
        track_states_list.append(track_row)

track_states_df = pd.DataFrame(track_states_list, columns=['num', 'Ux', 'Uy', 'PRES'])

track_states_df.to_csv("../Stochasticity/track_states/track_states_t10kN.csv", index=None)

