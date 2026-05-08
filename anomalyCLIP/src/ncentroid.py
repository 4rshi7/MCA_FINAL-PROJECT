import torch
import numpy as np

# Load a feature file that you know is 'Normal'
feats = np.load('normal.npy')
# Calculate the mean
ncentroid = torch.from_numpy(feats).mean(dim=0)
# Save it
torch.save(ncentroid, 'my_new_ncentroid.pt') 