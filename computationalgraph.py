import torch

# Input
x = torch.tensor(1.5, requires_grad=True)
print("Input x:", x.item())

# -------- Layer 1 (3 neurons + ReLU) --------
w00 = torch.tensor(0.5, requires_grad=True)
b00 = torch.tensor(0.1, requires_grad=True)

w01 = torch.tensor(-0.3, requires_grad=True)
b01 = torch.tensor(0.2, requires_grad=True)

w02 = torch.tensor(0.8, requires_grad=True)
b02 = torch.tensor(-0.1, requires_grad=True)

z1_0 = torch.relu(w00 * x + b00)
z1_1 = torch.relu(w01 * x + b01)
z1_2 = torch.relu(w02 * x + b02)

print("\nLayer 1 outputs (ReLU):")
print(z1_0.item(), z1_1.item(), z1_2.item())

# -------- Layer 2 (2 neurons + Sigmoid) --------
w10 = torch.tensor(0.7, requires_grad=True)
b10 = torch.tensor(0.1, requires_grad=True)

w11 = torch.tensor(-0.6, requires_grad=True)
b11 = torch.tensor(0.05, requires_grad=True)

z2_0 = torch.sigmoid(w10 * z1_0 + b10)
z2_1 = torch.sigmoid(w11 * z1_1 + b11)

print("\nLayer 2 outputs (Sigmoid):")
print(z2_0.item(), z2_1.item())

# -------- Combine + Tanh --------
combined = torch.tanh(z2_0 + z2_1)
print("\nCombined output (Tanh):", combined.item())

# -------- Output Layer (Linear) --------
w20 = torch.tensor(1.2, requires_grad=True)
b20 = torch.tensor(0.0, requires_grad=True)

output = w20 * combined + b20
print("\nFinal output:", output.item())

# -------- Backpropagation --------
output.backward()

print("\nGradient of output w.r.t input x:")
print(x.grad.item())
