"""
This is where the training loops happens, its job is to:
1. Obtain batches from the replay buffer.
2. Pass the board states through the network.
3. Calculate policy and value losses.
4. Run backpropagation.
5. Update the network parameters.
"""
