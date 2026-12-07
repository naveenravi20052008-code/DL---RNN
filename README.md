# DL- Developing a Recurrent Neural Network Model for Stock Prediction

## AIM
To develop a Recurrent Neural Network (RNN) model for predicting stock prices using historical closing price data.


## DESIGN STEPS
STEP 1:
Load and normalize data, create sequences.

STEP 2:
Convert data to tensors and set up DataLoader.

STEP 3:
Define the RNN model architecture.

STEP 4:
Summarize, compile with loss and optimizer.

STEP 5:
Train the model with loss tracking.

STEP 6:
Predict on test data, plot actual vs. predicted prices.


## PROGRAM

import io
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from google.colab import files

# Install torchinfo in Colab
%pip -q install torchinfo
from torchinfo import summary

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Upload the training and test CSV files
print("Upload trainset.csv and testset.csv")
uploaded = files.upload()

required_files = {"trainset.csv", "testset.csv"}
missing_files = required_files - set(uploaded.keys())
if missing_files:
    raise ValueError(
        f"Missing files: {sorted(missing_files)}. "
        "Upload both trainset.csv and testset.csv."
    )

# Load CSV files
df_train = pd.read_csv(io.BytesIO(uploaded["trainset.csv"]))
df_test = pd.read_csv(io.BytesIO(uploaded["testset.csv"]))

# Check and clean the Close column
for name, df in [("training", df_train), ("test", df_test)]:
    if "Close" not in df.columns:
        raise ValueError(f"The {name} CSV must contain a 'Close' column.")

    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df.dropna(subset=["Close"], inplace=True)

# Extract closing prices
train_prices = df_train["Close"].to_numpy(dtype=np.float32).reshape(-1, 1)
test_prices = df_test["Close"].to_numpy(dtype=np.float32).reshape(-1, 1)

print(f"Training rows: {len(train_prices)}")
print(f"Test rows: {len(test_prices)}")

# Normalize using training data only
scaler = MinMaxScaler()
scaled_train = scaler.fit_transform(train_prices).astype(np.float32)
scaled_test = scaler.transform(test_prices).astype(np.float32)

# Create sequences
def create_sequences(data, seq_length):
    x = []
    y = []

    for i in range(len(data) - seq_length):
        x.append(data[i:i + seq_length])
        y.append(data[i + seq_length])

    return np.array(x, dtype=np.float32), np.array(y, dtype=np.float32)


seq_length = 60

if len(scaled_train) <= seq_length:
    raise ValueError("trainset.csv must contain more than 60 valid closing prices.")

if len(scaled_test) <= seq_length:
    raise ValueError("testset.csv must contain more than 60 valid closing prices.")

x_train, y_train = create_sequences(scaled_train, seq_length)
x_test, y_test = create_sequences(scaled_test, seq_length)

print("Training sequence shapes:", x_train.shape, y_train.shape)
print("Test sequence shapes:", x_test.shape, y_test.shape)

# Convert data to PyTorch tensors
x_train_tensor = torch.tensor(x_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
x_test_tensor = torch.tensor(x_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

# Create a DataLoader for training
train_dataset = TensorDataset(x_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

# Define the RNN model
class RNNModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=1):
        super(RNNModel, self).__init__()

        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        output, _ = self.rnn(x)
        output = self.fc(output[:, -1, :])
        return output


# Select GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = RNNModel().to(device)

print("Training device:", device)
summary(model, input_size=(64, seq_length, 1))

# Set loss function and optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Train the model
def train_model(model, train_loader, criterion, optimizer, epochs=20):
    train_losses = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(x_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)
        train_losses.append(average_loss)

        print(f"Epoch [{epoch + 1}/{epochs}], Loss: {average_loss:.4f}")

    # Plot training loss
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training Loss Over Epochs")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.show()

    return train_losses


train_losses = train_model(
    model,
    train_loader,
    criterion,
    optimizer,
    epochs=20
)

# Predict on the test set
model.eval()

with torch.no_grad():
    predicted = model(x_test_tensor.to(device)).cpu().numpy()
    actual = y_test_tensor.cpu().numpy()

# Convert predictions back to the original price scale
predicted_prices = scaler.inverse_transform(predicted).ravel()
actual_prices = scaler.inverse_transform(actual).ravel()

# Calculate test metrics
mae = mean_absolute_error(actual_prices, predicted_prices)
rmse = np.sqrt(mean_squared_error(actual_prices, predicted_prices))

print(f"Test MAE: {mae:.4f}")
print(f"Test RMSE: {rmse:.4f}")
print(f"Last predicted price: {predicted_prices[-1]:.4f}")
print(f"Last actual price: {actual_prices[-1]:.4f}")

# Plot actual versus predicted prices
plt.figure(figsize=(10, 6))
plt.plot(actual_prices, label="Actual Price")
plt.plot(predicted_prices, label="Predicted Price")
plt.xlabel("Time")
plt.ylabel("Price")
plt.title("Stock Price Prediction using RNN")
plt.legend()
plt.grid(alpha=0.25)
plt.show()




### OUTPUT
<img width="697" height="400" alt="image" src="https://github.com/user-attachments/assets/59228d86-c1a9-4f4f-8b66-2c433dfdde84" />

<img width="742" height="485" alt="image" src="https://github.com/user-attachments/assets/af86a47d-52d1-44e1-aaa6-523c9ba72024" />

<img width="740" height="442" alt="image" src="https://github.com/user-attachments/assets/41cb62fd-81f6-40b5-9f34-a73a63f209e2" />


## RESULT
Thus, a Recurrent Neural Network (RNN) model for predicting stock prices using historical closing price data has been developed successfully
