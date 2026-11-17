"""
This is where the training loops happens, its job is to:
1. Obtain batches from the replay buffer.
2. Pass the board states through the network.
3. Calculate policy and value losses.
4. Run backpropagation.
5. Update the network parameters.
"""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data import random_split
import os
import tempfile
from pathlib import Path
def save_checkpoint(checkpoint,destination):
    """This function writes a checkpoint of the training process of a model"""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)

    try:
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, destination)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
def train(model,dataset,epochs, batch_size,lr, device,latest_path, best_path, blocks, channels,checkpoint=None):
    train_size=int(len(dataset)*0.8)
    if len(dataset) < 2:
        raise ValueError("Need at least two examples for training/validation")
    validation_size=len(dataset)-train_size
    train_dataset,val_dataset=random_split(
        dataset,
        [train_size,validation_size],
        generator=torch.Generator().manual_seed(42),
    )
    train_dataloader=DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    val_dataloader=DataLoader(val_dataset,batch_size=batch_size)
    model=model.to(device)

    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    start_epoch = 0
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = checkpoint["epoch"]
    end_epoch = start_epoch + epochs
    best_validation_loss=float("inf")#We track the best validation loss
    for epoch in range(start_epoch + 1, end_epoch + 1):
        model.train()
        total_policy_loss=0
        total_value_loss=0
        example_count=0
        for states,target_policies,target_values in train_dataloader:
            states=states.to(device)
            target_policies=target_policies.to(device)
            target_values=target_values.to(device)
            optimizer.zero_grad()
            policy_logits,predicted_values=model(states)
            policy_loss=-(
                            target_policies * #by multiplying the target policies with the probabilities, moves with larger target probabilities receive greater weight
                            F.log_softmax(policy_logits,dim=1)#We transform the raw scores into probabilities across the moves in each example
                            ).sum(dim=1).mean()
            value_loss=F.mse_loss(predicted_values,target_values)#We use the mean squared error loss to calculate the difference between predicted and actual values
            loss=policy_loss+value_loss
            loss.backward()#We calculate the gradients
            optimizer.step()#Then update the model's parameters
            current_batch_size=states.shape[0]
            total_policy_loss+=policy_loss.item()*current_batch_size
            total_value_loss+=value_loss.item()*current_batch_size
            example_count+=current_batch_size
        if example_count==0:
                            raise ValueError("Training dataset is empty")
        train_policy_loss=total_policy_loss/example_count
        train_value_loss=total_value_loss/example_count
        metrics=validate(model,val_dataloader,device)
        combined_val_loss=metrics["loss"]
        is_best=combined_val_loss<best_validation_loss
        if(is_best):
             best_validation_loss=combined_val_loss
        print(
                    f"Epoch {epoch}/{end_epoch} | "
                    f"Train policy: {train_policy_loss:.4f}, "
                    f"value: {train_value_loss:.4f} | "
                    f"Validation policy: {metrics['policy_loss']:.4f}, "
                    f"value: {metrics['value_loss']:.4f}"
        )
        checkpoint = {#We save the checkpoint with the details of the model to resume our training here after getting new training data
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "best_validation_loss": best_validation_loss,
            "architecture": {
                "blocks": blocks,
                "channels": channels,
            },
        }
        save_checkpoint(checkpoint,latest_path)
        if(is_best):
            save_checkpoint(checkpoint,best_path)

        
def validate(model,loader,device):
    model.eval()
    total_policy_loss=0
    total_value_loss=0
    example_count=0
    with torch.no_grad():
        for states,target_policies,target_values in loader:
            states=states.to(device)
            target_policies=target_policies.to(device)
            target_values=target_values.to(device)

            policy_logits,predicted_values=model(states)
            policy_loss=-(
                target_policies * #by multiplying the target policies with the probabilities, moves with larger target probabilities receive greater weight
                F.log_softmax(policy_logits,dim=1)#We transform the raw scores into probabilities across the moves in each example
                ).sum(dim=1).mean()
            value_loss=F.mse_loss(predicted_values,target_values)#We use the mean squared error loss to calculate the difference between predicted and actual values
            batch_size=states.shape[0]
            total_policy_loss+=policy_loss.item()*batch_size
            total_value_loss+=value_loss.item()*batch_size
            example_count+=batch_size
        if example_count==0:
                raise ValueError("Validation dataset is empty")
        policy_loss=total_policy_loss/example_count
        value_loss=total_value_loss/example_count
        return {
                "policy_loss":policy_loss,
                "value_loss":value_loss,
                "loss":policy_loss+value_loss
            }