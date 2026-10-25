"""
This files handles the encoding of the current board state into tensors that our neural network will be able to use,
it will also handle the converting of moves into indices and the building of action masks (Action masking is a technique that helps reinforcement learning agents avoid selecting invalid actions by providing a binary mask that indicates which actions are valid in the current state)
"""