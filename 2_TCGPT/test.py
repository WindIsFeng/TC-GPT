import torch
from torch import nn, optim
import torch.utils.data as tud
import pickle
import time
from model import *

with open('./data/train_data.pkl', 'rb') as f:
    train_data = pickle.load(f)

full_dataset = list(train_data)
total_size = len(full_dataset)

full_dataset[:, int(0.9*total_size)]