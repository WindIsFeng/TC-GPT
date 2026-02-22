import torch
import pickle
import numpy as np
import pandas as pd 
from model import GPT
from tqdm import tqdm
import multiprocessing as mp
from itertools import chain

def generate_track(args):
    i, genesis, model, device = args
    
    # get realization and year
    real = genesis['realization']
    year = genesis['year']

    # get state including ux, uy, pres
    ux = genesis['Ux']
    uy = genesis['Uy']
    pres = genesis['PRES']
    genesis_state = (ux, uy, pres)

    # generate one track
    track = model.generate(genesis_state, temperature=1, top_k=None)
    
    # create rows for this track
    track_rows = [[track[j][0], track[j][1], track[j][2], real, year, i] for j in range(len(track))]
    
    return track_rows

def main():
    # get all genesis points
    sampled_geneses = pd.read_csv('../Genesis/sampled_geneses_05.csv')
    total_num = len(sampled_geneses)

    # get the device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # put the model on the device
    model = GPT().to(device)
    model.load_state_dict(torch.load('./assets/TCGPT_05.pt', map_location=device))
    model.eval()

    # prepare arguments for parallel processing
    args_list = [(i, sampled_geneses.iloc[i], model, device) for i in range(total_num)]

    # create a pool of workers
    with mp.Pool(processes=mp.cpu_count()) as pool:
        # process tracks in parallel with progress bar
        results = list(tqdm(pool.imap(generate_track, args_list), total=total_num))

    # flatten the results list
    generated_tracks = list(chain.from_iterable(results))

    # Save the final results
    df = pd.DataFrame(generated_tracks, columns=['Ux', 'Uy', 'PRES', 'realization', 'year', 'num'])
    df.to_csv('track_states_05_kN.csv', index=False)

if __name__ == '__main__':
    main()