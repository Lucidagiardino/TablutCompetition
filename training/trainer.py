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
def train(model,dataset,epochs, batch_size,lr, device):
    train_size=int(len(dataset)*0.8)
    if len(dataset) < 2:
        raise ValueError("Need at least two examples for training/validation")
    validation_size=len(dataset)-train_size
    train_dataset,val_dataset=random_split(
        dataset,
        [train_size,validation_size]
    )
    train_dataloader=DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    val_dataloader=DataLoader(val_dataset,batch_size=batch_size)
    model=model.to(device)

    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    for epoch in range(1,epochs+1):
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
        print(
                    f"Epoch {epoch}/{epochs} | "
                    f"Train policy: {train_policy_loss:.4f}, "
                    f"value: {train_value_loss:.4f} | "
                    f"Validation policy: {metrics['policy_loss']:.4f}, "
                    f"value: {metrics['value_loss']:.4f}"
            )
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