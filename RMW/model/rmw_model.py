import pandas as pd
import numpy as np 
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split

# Define the neural network model
class RMWPredictor(nn.Module):
    def __init__(self):
        super(RMWPredictor, self).__init__()
        self.fc1 = nn.Linear(3, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.fc3 = nn.Linear(128, 64)
        self.bn3 = nn.BatchNorm1d(64)
        self.fc4 = nn.Linear(64, 1)
        self.dropout = nn.Dropout(0.2)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = self.relu(self.bn3(self.fc3(x)))
        x = self.fc4(x)  # No activation in the final layer (regression)
        return x

if __name__ == "__main__":
    # Read data
    data = pd.read_csv("../extract/rmw_data.csv")

    num_samples = len(data)
    latitudes = torch.Tensor(data.LAT.values.reshape(-1,1))
    longitudes = torch.Tensor(data.LON.values.reshape(-1,1))
    pressures = torch.Tensor(data.USA_PRES.values.reshape(-1,1))
    rmw_values = torch.Tensor(data.USA_RMW.values.reshape(-1,1))

    # Prepare dataset
    X = torch.cat([latitudes, longitudes, pressures], dim=1)
    y = np.log(rmw_values)

    # Split into training (80%) and validation (20%) sets
    train_size = int(0.8 * num_samples)
    valid_size = num_samples - train_size
    train_dataset, valid_dataset = random_split(TensorDataset(X, y), [train_size, valid_size])

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=128, shuffle=False)

    # Initialize model, loss function, and optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RMWPredictor().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training loop with validation and early stopping
    num_epochs = 100
    best_val_loss = float("inf")
    best_model_path = "best_rmw_model.pt"

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            optimizer.zero_grad()
            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validation phase
        model.eval()
        valid_loss = 0
        with torch.no_grad():
            for batch_X, batch_y in valid_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                predictions = model(batch_X)
                loss = criterion(predictions, batch_y)
                valid_loss += loss.item()

        valid_loss /= len(valid_loader)

        print(f"Epoch [{epoch+1}/{num_epochs}] - Train Loss: {train_loss:.4f}, Valid Loss: {valid_loss:.4f}")

        # Save the best model
        if valid_loss < best_val_loss:
            best_val_loss = valid_loss
            torch.save(model.state_dict(), best_model_path)
            print(f"Best model saved at epoch {epoch+1} with validation loss {valid_loss:.4f}")

    print("Training complete. Best model saved as", best_model_path)
