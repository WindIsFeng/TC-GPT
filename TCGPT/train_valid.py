import torch
from torch import nn, optim
import torch.utils.data as tud
import pickle
import time
from tqdm import tqdm
from model import *


class MyDataSet(tud.Dataset):
    """
    add batch padding method in dataloader

    """
    def __init__(self, data):
        self.data = data

    def __getitem__(self, item):
        t = self.data[item]

        input = t[:-1]
        output = t[1:]
        input_len = len(input)
        output_len = len(output)

        return {"input": input,  "input_len": input_len,
                "output": output, "output_len": output_len}

    def __len__(self):
        return len(self.data)

    def batch_padding(self, batch):
        input_lens = [t["input_len"] for t in batch]
        output_lens = [t["output_len"] for t in batch]

        input_maxlen = max(input_lens)
        output_maxlen = max(output_lens)

        for t in batch:
            t["input"].extend([0]*(input_maxlen-t["input_len"]))
            t["output"].extend([0]*(output_maxlen-t["output_len"]))
        inputs = torch.tensor([t["input"] for t in batch], dtype=torch.long)
        outputs = torch.tensor([t["output"] for t in batch], dtype=torch.long)

        return inputs, outputs

def num_parameters(model):
    """number of parameters in the model

    Args:
        model (torch model): instantiated by TCGPT class
    """
    total_params = sum(p.numel() for p in model.parameters())
    print(f'number of total parameters: {total_params:.2f}')
    total_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'number of trainable parameters: {total_trainable_params:.2f}')


def epoch_time(start_time, end_time):
    elapsed_time = end_time - start_time
    elapsed_mins = int(elapsed_time / 60)
    elapsed_secs = int(elapsed_time - (elapsed_mins * 60))
    return elapsed_mins, elapsed_secs

def train(model, train_loader, valid_loader, clip=1):
    model.train()

    criterion = nn.CrossEntropyLoss(ignore_index=0).to(device)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=5e-4,
        weight_decay=0.001  # Add weight decay parameter
    )

    # Add learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,  # Total number of epochs
        eta_min=1e-6   # Minimum learning rate
    )

    best_valid_loss = float('inf')

    for epoch in range(epochs):
        # Training
        model.train()
        epoch_loss = 0
        start_time = time.time()
        
        for i, (dec_inputs, dec_outputs) in enumerate(tqdm(train_loader)):
            optimizer.zero_grad()
            dec_inputs, dec_outputs = dec_inputs.to(device), dec_outputs.to(device)
            outputs, dec_self_attns = model(dec_inputs)
            loss = criterion(outputs.view(-1, outputs.size(-1)), dec_outputs.view(-1))
            epoch_loss += loss.item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            
        train_loss = epoch_loss / len(train_loader)

        # Validation
        model.eval()
        valid_loss = 0
        
        with torch.no_grad():
            for dec_inputs, dec_outputs in valid_loader:
                dec_inputs, dec_outputs = dec_inputs.to(device), dec_outputs.to(device)
                outputs, _ = model(dec_inputs)
                loss = criterion(outputs.view(-1, outputs.size(-1)), dec_outputs.view(-1))
                valid_loss += loss.item()
        
        valid_loss = valid_loss / len(valid_loader)
        
        # Save the best model
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            torch.save(model.state_dict(), './assets/TCGPT_03_best.pt')
        
        # Save latest model
        torch.save(model.state_dict(), './assets/TCGPT_03_latest.pt')
        
        # Step the scheduler
        scheduler.step()
            
        end_time = time.time()
        epoch_mins, epoch_secs = epoch_time(start_time, end_time)
        
        print(f'Epoch: {epoch + 1:02} | Time: {epoch_mins}m {epoch_secs}s')
        print(f'\tTrain Loss: {train_loss:.3f} | Valid Loss: {valid_loss:.3f}')
    
    print("Training finished!")

if __name__== '__main__':

    batch_size = 32
    epochs = 100

    with open('./data/train_data_03.pkl', 'rb') as f:
        train_data = pickle.load(f)
    
    full_dataset = list(train_data)
    total_size = len(full_dataset)

    train_dataset = MyDataSet(full_dataset[:int(0.9*total_size)])
    valid_dataset = MyDataSet(full_dataset[int(0.9*total_size):])

    train_loader = tud.DataLoader(train_dataset, batch_size=batch_size, collate_fn=train_dataset.batch_padding)
    valid_loader = tud.DataLoader(valid_dataset, batch_size=batch_size, collate_fn=valid_dataset.batch_padding)
    
    # initiate the model
    model = GPT().to(device)

    # train the model
    train(model, train_loader, valid_loader)
