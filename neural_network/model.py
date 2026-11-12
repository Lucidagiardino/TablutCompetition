"""
This file defines the neural network architecture
"""
import torch
import torch.nn as nn
class TablutNet(nn.Module):
    def __init__(self,num_res_blocks=5):
        '''We use convolution for this task because Tablut contains spatial patterns that are meaningful to the game result
        Convolution learns spatial features, for example a capture pattern discovered in one area can help recognize a similar pattern elsewhere.'''
        super().__init__()
        self.conv=nn.Conv2d(#We give in input a [B,5,9,9] vector
            in_channels=5,#We take the 5 input channels
            out_channels=64,#and learn 64 new feature maps 
            kernel_size=3,#using a 3x3 filter, it examines a 3x3 neightborhood in all input channels and produces an output number
            padding=1,#Padding adds a one cell border of 0 around the input so a 3x3 filter can also operate around the edges
        )#And it returns a [B,64,9,9] vector, where the 64 represents the learned feature maps
        self.batch_norm=nn.BatchNorm2d(#This layer normalizes the feature maps produced by the convolution, without changing its dimension 
            num_features=64#This is the number of feature channels the layer normalizes on
        )#It doesn't change the dimension of the vector
        self.relu=nn.ReLU(#Applies the rectified linear unit function element-wise, this means that the values above 0 are kept the same while the values below 0 are turned into zeros

        )#It doesn't change the dimension of the vector
        self.blocks = nn.Sequential(#Sequential chains together a list of layers,and executes them one after another
            *[ResidualBlock() for _ in range(num_res_blocks)]#We use num_res_blocks instances of our custom Residual block
        )#The dimension of the vector doesn't change
        self.policy_head = nn.Conv2d(#From our 64 feature maps we construct 32 new feature maps
             in_channels=64,
             out_channels=32,
             kernel_size=1
        )#The result is a [B,32,9,9] vector where 32 is the number of movement options for each starting square
        self.flatten=nn.Flatten()#We flatten the vector into a [B,32*9*9] vector
        self.value_head = nn.Sequential(#The value head predicts how favorable the position is for the player whose turn it is ,it produces a value near 1 if the position is favorable, near -1 if it is unfavorable and near 0 if it is balanced
             nn.Conv2d(
                       in_channels=64,#We take the 65 feature maps 
                       out_channels=1,#And we turn them into one learned number
                       kernel_size=1#And we explore a 1x1 neighborhood for this
                       ),#The result is a [B,1,9,9] vector
            nn.BatchNorm2d(1),#We normalize the batch on a single channel
            nn.ReLU(#Applies the rectified linear unit function element-wise, this means that the values above 0 are kept the same while the values below 0 are turned into zeros
            ),#It doesn't change the dimension of the vector
            nn.Flatten(),#We flatten the vector into a [B,9*9] vector
            nn.Linear(#We apply the y=x*A^T + b where y in the output vector, x is in the input vector, A is the learned feature matrix and b is the bias
                 81,64
                 ),#The result is a [B,64] vector
            nn.ReLU(),
            nn.Linear(64, 1),# [B, 1], for each element in the batch we obtain a single value
            nn.Tanh(),#This turns any real number into a number between -1 and +1
        )
    def forward(self,states):
        #This reshapes the states into a shape suitable for convolution,-1 tells pytorch to infer the batch size
        #The result will be a [B,5,9,9] where B is the batch size,5(number of channels) is the number of channels and 9 is the weight(rows) and height(columns)
        #The channels are :
        #Channel 0: White soldiers
        #Channel 1: Black soldiers
        #Channel 2: King
        #Channel 3: Side to move
        #Channel 4: Citadels
        x=states.reshape(-1,5,9,9)
        x=self.conv(x)
        x=self.batch_norm(x)
        x=self.relu(x)
    
        x=self.blocks(x) #We have a tensor of board features [B,64,9,9]
        #The policy head turns the feature maps into a score for every possible move
        policy_map=self.policy_head(x) 
        policy_map = policy_map.permute(0, 2, 3, 1)
        policy_logits=self.flatten(policy_map)
        value=self.value_head(x)
        return policy_logits,value
class ResidualBlock(nn.Module):
        '''A residual block is a group of layers that learns to modify its input, rather than replacing it completely, it sums its original input to the result of the transformatios done in the layers to obtain the outputs'''
        def __init__(self):
            super().__init__()
            self.conv1=nn.Conv2d(#This layer transforms the 64 existing feature maps into 64 new feature maps
                 in_channels=64,
                 out_channels=64,
                 kernel_size=3,
                 padding=1
            )#The shape of the vector doesn't change
            self.batch_norm_1=nn.BatchNorm2d(#This layer normalizes the feature maps produced by the convolution, without changing its dimension 
                    num_features=64#This is the number of feature channels the layer normalizes on
                )#It doesn't change the dimension of the vector
            self.relu=nn.ReLU()#Applies the rectified linear unit function element-wise, this means that the values above 0 are kept the same while the values below 0 are turned into zeros
            self.conv2=nn.Conv2d(#This layer transforms the 64 existing feature maps into 64 new feature maps
                             in_channels=64,
                             out_channels=64,
                             kernel_size=3,
                             padding=1
                        )#The shape of the vector doesn't change
            self.batch_norm_2=nn.BatchNorm2d(#This layer normalizes the feature maps produced by the convolution, without changing its dimension 
                                num_features=64#This is the number of feature channels the layer normalizes on
                            )#It doesn't change the dimension of the vector
        def forward(self,x):
             input=x
             output=self.conv1(x)
             output=self.batch_norm_1(output)
             output=self.relu(output)
             output=self.conv2(output)
             output=self.batch_norm_2(output)
             output=output+input #Our output is given by the transformations we performed + our original input
             return self.relu(output)