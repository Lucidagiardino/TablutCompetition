"""
This is where the training loops happens, its job is to:
1. Obtain batches from the replay buffer.
2. Pass the board states through the network.
3. Calculate policy and value losses.
4. Run backpropagation.
5. Update the network parameters.
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


class TablutDataset(Dataset):
    """
    Loads a JSONL file produced by SelfPlayRunner.
    Each record: {"state": float[405], "policy": float[2592], "value": float}
    """

    def __init__(self, path: str):
        self.states   = []
        self.policies = []
        self.values   = []

        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                self.states  .append(r["state"])
                self.policies.append(r["policy"])
                self.values  .append([r["value"]])

        # Convert to tensors once — much faster than per-item conversion
        self.states   = torch.tensor(self.states,   dtype=torch.float32)
        self.policies = torch.tensor(self.policies, dtype=torch.float32)
        self.values   = torch.tensor(self.values,   dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, idx):
        return self.states[idx], self.policies[idx], self.values[idx]


def train(
    model,
    dataset: TablutDataset,
    epochs:     int   = 50,
    batch_size: int   = 256,
    lr:         float = 1e-3,
    device:     str   = "cpu",
) -> None:
    """
    Trains model in-place. Prints per-epoch loss breakdown.

    Loss = policy_loss + value_loss
      policy_loss: soft cross-entropy  (KL between MCTS distribution and NN output)
      value_loss:  MSE between predicted value and actual game outcome
    """
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=min(4, torch.get_num_threads()),
        pin_memory=(device != "cpu"),
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    # Cosine schedule: smoothly decays LR to near zero over all epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    model.to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = policy_loss_sum = value_loss_sum = 0.0
        n_batches = 0

        for states, policies, values in tqdm(loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            states   = states  .to(device)
            policies = policies.to(device)
            values   = values  .to(device)

            policy_logits, value_preds = model(states)

            # Soft cross-entropy: sum over actions of (target * log_softmax(logits))
            # This is the right loss when the target is a distribution, not a one-hot.
            log_probs   = F.log_softmax(policy_logits, dim=1)
            policy_loss = -(policies * log_probs).sum(dim=1).mean()

            # MSE on value: both target and prediction are in [-1, +1]
            value_loss = F.mse_loss(value_preds, values)

            loss = policy_loss + value_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss      += loss.item()
            policy_loss_sum += policy_loss.item()
            value_loss_sum  += value_loss.item()
            n_batches       += 1

        scheduler.step()

        avg = lambda x: x / max(n_batches, 1)
        current_lr = scheduler.get_last_lr()[0]
        print(
            f"Epoch {epoch:3d}/{epochs}"
            f"  loss={avg(total_loss):.4f}"
            f"  policy={avg(policy_loss_sum):.4f}"
            f"  value={avg(value_loss_sum):.4f}"
            f"  lr={current_lr:.2e}"
        )
