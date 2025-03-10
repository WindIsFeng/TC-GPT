import torch
from torch import nn, optim
import torch.utils.data as tud
import pickle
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

def train(model, data_loader, clip=1):
    model.train()
    criterion = nn.CrossEntropyLoss(ignore_index=0).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(epochs):
        epoch_loss = 0
        start_time = time.time()
        for i, (dec_inputs, dec_outputs) in enumerate(tqdm(data_loader)):
        
            optimizer.zero_grad()

            dec_inputs, dec_outputs = dec_inputs.to(device), dec_outputs.to(device)
            outputs, dec_self_attns = model(dec_inputs)

            loss = criterion(outputs, dec_outputs.view(-1))
            epoch_loss += loss.item()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)

            optimizer.step()
        end_time = time.time()

        torch.save(model.state_dict(), 'TCGPT.pt')

        epoch_mins, epoch_secs = epoch_time(start_time, end_time)
        print(f'Epoch: {epoch + 1:02} | Time: {epoch_mins}m {epoch_secs}s')
        print(f'\tTrain Loss: {train_loss:.3f}')

if __name__== '__main__':
    with open('./data/train_data.pkl', 'rb') as f:
        train_data = pickle.load(f)
    train_num_data = list(train_data)

    batch_size = 8
    epochs = 30
    dataset = MyDataSet(train_num_data)
    data_loader = tud.DataLoader(dataset, batch_size=batch_size, collate_fn=dataset.batch_padding)

    model = GPT().to(device)

    # model.load_state_dict(torch.load('GPT2.pt'))

    train(model, data_loader)
