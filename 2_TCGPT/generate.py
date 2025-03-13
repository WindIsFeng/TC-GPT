import torch
import pickle

from model import GPT

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = GPT().to(device)
    model.load_state_dict(torch.load('./assets/TCGPT_v0.pt', map_location=device))

    model.eval()
    
    genesis = (-4, -2, 1005)
    
    track = model.generate(genesis)

    print(track)
