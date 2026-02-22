import torch
import pickle
import numpy as np
import pandas as pd 
from model import GPT
from tqdm import tqdm

# get all genesis points
sampled_geneses = pd.read_csv('../Genesis/sampled_geneses_05.csv')
total_num = len(sampled_geneses)

# get the device
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# put the model on the device
model = GPT().to(device)

# load model weights
model.load_state_dict(torch.load('./assets/TCGPT_05.pt', map_location=device))

# evaluation mode
model.eval()

# create a new dataframe to save generated tracks
generated_tracks = []
save_frequency = 100000 # save every 100k tracks

# generate tracks
for i in tqdm(range(total_num)):
    # get one genesis
    genesis = sampled_geneses.iloc[i]

    # get realization and year
    real = genesis['realization']
    year = genesis['year']

    # get state including ux, uy, pres
    ux = genesis['Ux']
    uy = genesis['Uy']
    pres = genesis['PRES']
    genesis_state = (ux, uy, pres)

    # generate one track
    track = model.generate(genesis_state, temperature=1, top_k=1)

    for j in range(len(track)):
        row = [track[j][0], track[j][1], track[j][2], real, year, i]
        generated_tracks.append(row)
    
    # save frequently and clear list
    if (i+1) % save_frequency == 0:
        df = pd.DataFrame(generated_tracks, columns=['Ux', 'Uy', 'PRES', 'real', 'year', 'num'])
        df.to_csv(f'./track_states_05_kN/generated_tracks_{(i+1)//save_frequency}.csv', index=False)
        generated_tracks = []  # clear the list to free memory
        del df

# save any remaining tracks
if generated_tracks:
    df = pd.DataFrame(generated_tracks, columns=['Ux', 'Uy', 'PRES', 'real', 'year', 'num'])
    df.to_csv('./track_states_05_kN/generated_tracks_final.csv', index=False)
