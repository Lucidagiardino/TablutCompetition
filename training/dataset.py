import torch
from torch.utils.data import Dataset,DataLoader
import json
import math
class TablutDataset(Dataset):
    def __init__(self,file_path):
        self.states=[]
        self.policies=[]
        self.values=[]

        with open(file_path,encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):#For every line in the file
                if not line.strip():#If the line is empty
                    continue #Skip the line
                try:
                    example=json.loads(line)
                    self.validate_example(example)
                    #The state value is the current state of the board, the first 81 values represent the presence of a white piece, the subsequent 81 the present of a black piece
                    #the next 81 tell us if the king is on that cell,then 81 values to symbolize whose turn it is, and the last 81 tell us if that cell is the citadel
                    self.states.append(torch.tensor(example["state"],dtype=torch.float32))
                    #Policy has dimension 2592, which is 81 starting cells × 4 directions × 8 distances, the value of each move represents how often MCTS visited it
                    self.policies.append(torch.tensor(example["policy"],dtype=torch.float32))
                    #Value is 1.0 if the player whose turn it is in the state won in the end, -1.0 if that player eventually lost, or 0.0 for a draw or unfinished game
                    self.values.append(torch.tensor([example["value"]],dtype=torch.float32))
                except (ValueError, KeyError, TypeError) as error:
                    raise ValueError(
                        f"{file_path}, line {line_number}: {error}"
                    ) from error
        if not self.states:
            raise ValueError(f"No examples found in {file_path}")
    def __len__(self):
        return len(self.states)
    def __getitem__(self, index):
        return self.states[index], self.policies[index],self.values[index]
    def validate_example(self,example):
        correct_state_lenght=405
        correct_policy_lenght=2592
        state=example["state"]
        policy=example["policy"]
        if len(state) != correct_state_lenght:
            raise ValueError(f"State list shape not correct, expected {correct_state_lenght} but found {len(state)}")
        if len(policy) != correct_policy_lenght:
            raise ValueError(f"Policy list shape not correct, expected {correct_policy_lenght} but found {len(policy)}")
        v=example["value"]
        if not (v==-1.0 or v==1.0 or v==0):
            raise ValueError("match value outside of the expected possible values")
        if not all(x in (0,1) for x in state):
            raise ValueError("state values should always be binary (0 or 1)")
        turn = state[243:324]
        #The turn player part of the state must be either all 0 or all 1
        if not all(x == turn[0] for x in turn):
            raise ValueError("Turn plane must be entirely 0 or entirely 1")
        # Policy must contain finite, nonnegative numbers.
        if not all(
            isinstance(x, (int, float)) and math.isfinite(x) and x >= 0
            for x in policy
        ):
            raise ValueError("Policy must contain finite, nonnegative numbers")
        #Policy probabilities must sum up to 1
        if not math.isclose(sum(policy), 1.0, rel_tol=0, abs_tol=1e-5):
            raise ValueError("Policy probabilities must sum to 1")