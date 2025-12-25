PyTorch Computational Graph Assignment

This project demonstrates how to build a complete computational graph manually using PyTorch.

The goal of this assignment is to understand how PyTorch automatic differentiation works using requires_grad and backward without using high level modules.

Project Description

A simple neural computation graph is implemented step by step using PyTorch tensors only.

The graph consists of:
Input value
First hidden layer with three neurons using ReLU activation
Second hidden layer with two neurons using Sigmoid activation
Combination of outputs followed by Tanh activation
Final output layer with linear activation

All weights and biases are created manually and have requires_grad set to True.

After computing the forward pass, backpropagation is applied to calculate the gradient of the output with respect to the input.

Files

computationalgraph.py
Contains the full implementation of the computational graph and gradient calculation.

How to Run

Make sure PyTorch is installed, then run the following command inside the project folder:

python computationalgraph.py

Output

The program prints:
Input value
Outputs of each layer
Final output
Gradient of the output with respect to the input

Author

Mohamed Elsayed
Faculty of Computers and Information
