import os
import json
import yaml
import torch
import torch.nn as nn
import torch.optim as optim

# ====================== PATHS ======================
DATA_DIR = "data/processed"
MODEL_PATH = "model.pt"
METRICS_PATH = "metrics.json"

# ====================== LOAD PARAMETERS ======================
with open("params.yaml", "r", encoding="utf-8") as f:
    params = yaml.safe_load(f)

EPOCHS = params.get("epochs", 2)
LR = params.get("lr", 0.001)
BATCH_SIZE = params.get("batch_size", 64)
ACTIVATION = params.get("activation", "relu")
OPTIMIZER_NAME = params.get("optimizer", "adam")
MOMENTUM = params.get("momentum", 0.9)

print(f"Training with: epochs={EPOCHS}, lr={LR}, batch_size={BATCH_SIZE}, "
      f"activation={ACTIVATION}, optimizer={OPTIMIZER_NAME}")

# ====================== LOAD DATA ======================
train_images, train_labels = torch.load(os.path.join(DATA_DIR, "train.pt"))
test_images, test_labels = torch.load(os.path.join(DATA_DIR, "test.pt"))

# Normalize (good practice for stability)
train_images = train_images / 255.0
test_images = test_images / 255.0

# ====================== MODEL DEFINITION ======================
class SimpleCNN(nn.Module):
    def __init__(self, activation="relu"):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, kernel_size=3)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(8 * 13 * 13, 10)
        
        # Activation function selection
        if activation == "relu":
            self.act = nn.ReLU()
        elif activation == "leaky_relu":
            self.act = nn.LeakyReLU(negative_slope=0.01)
        elif activation == "gelu":
            self.act = nn.GELU()
        else:
            self.act = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.act(self.conv(x)))
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


model = SimpleCNN(activation=ACTIVATION)

# ====================== LOSS & OPTIMIZER ======================
criterion = nn.CrossEntropyLoss()

if OPTIMIZER_NAME == "adam":
    optimizer = optim.Adam(model.parameters(), lr=LR)
elif OPTIMIZER_NAME == "sgd":
    optimizer = optim.SGD(model.parameters(), lr=LR)
elif OPTIMIZER_NAME == "sgd_momentum":
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
else:
    optimizer = optim.Adam(model.parameters(), lr=LR)

# ====================== TRAINING LOOP ======================
model.train()
for epoch in range(EPOCHS):
    for i in range(0, len(train_images), BATCH_SIZE):
        x_batch = train_images[i:i + BATCH_SIZE]
        y_batch = train_labels[i:i + BATCH_SIZE]

        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(x_batch)
        loss = criterion(outputs, y_batch)

        # === Forward & Backward Pass Inspection (only first batch of first epoch) ===
        if epoch == 0 and i == 0:
            print("\n=== Forward & Backward Pass Inspection ===")
            print(f"Forward pass - Sample outputs (first 3): {outputs[0:3].detach().cpu().numpy()}")
            print(f"Forward pass - Loss: {loss.item():.4f}")

        # Backward pass
        loss.backward()

        if epoch == 0 and i == 0:
            grad_norm = model.conv.weight.grad.norm().item()
            print(f"Backward pass - Conv weight gradient norm: {grad_norm:.6f}")

        optimizer.step()

        if epoch == 0 and i == 0:
            print("Optimizer step completed.\n")

    print(f"Epoch {epoch + 1}/{EPOCHS}, Loss: {loss.item():.4f}")

# ====================== EVALUATION ======================
model.eval()
correct = 0
total = 0

with torch.no_grad():
    outputs = model(test_images)
    _, predicted = torch.max(outputs, 1)
    total = test_labels.size(0)
    correct = (predicted == test_labels).sum().item()

accuracy = correct / total
print(f"\nTest Accuracy: {accuracy:.4f}")

# ====================== SAVE OUTPUTS ======================
torch.save(model.state_dict(), MODEL_PATH)

metrics = {"accuracy": round(accuracy, 4)}
with open(METRICS_PATH, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

print(f"Model saved to {MODEL_PATH}")
print(f"Metrics saved to {METRICS_PATH}")