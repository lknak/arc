import os
import json
import torch, numpy as np
import torch.nn.functional as F
from torch.utils.data import Dataset
from utils.augmentation_funs import *

AUGMENTATIONS = {
    'rotations' :   [idn, Rot90(90), Rot90(180), Rot90(270)],
    'mirrors':      [idn, Mirror([0]), Mirror([1]), Mirror([0, 1])],
    'colorshift':   [idn] + [ColorShift(i) for i in range(1, 100)]
}


class ARCDataset(Dataset):
    def __init__(self, config, is_validation=False):

        self.config = config

        self.data_path = self.config['data_path'] if not is_validation else self.config['validation_path']
        self.augmentations = self.config['augmentations'] if not is_validation else []
        self.ncolors = N_COLORS
        self.img_size = self.config['img_size']

        self.samples = [file for file in sorted(os.listdir(self.data_path)) if file.endswith('.json')]

        # prepare augmentations and add to samples
        self.augmentations = [AUGMENTATIONS[n] for n in self.augmentations]
        self.n_augmentations = np.array([len(l) for l in self.augmentations])

        self._len = len(self.samples) * int(np.prod(self.n_augmentations))
        
    def __len__(self):
        return self._len
    
    def __getitem__(self, idx):
        file_path = os.path.join(self.data_path, self.samples[idx % len(self.samples)])
        
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        d_in = [torch.tensor(d['input']) for d in data['train'] + data['test']]
        d_out = [torch.tensor(d['output']) for d in data['train'] + data['test']]
        
        # apply augmentation funs
        for i, l in enumerate(self.augmentations):
            f = l[(idx // np.prod(self.n_augmentations[:i])) % self.n_augmentations[i]]
            d_in = [f(t) for t in d_in]
            d_out = [f(t) for t in d_out]
        
        # increase colors by 1 for background padding with 0s
        d_in = [t + 1 for t in d_in]
        d_out = [t + 1 for t in d_out]
        
        for i, d_t in enumerate([d_in, d_out]):
            for j, el in enumerate(d_t):
                d_t[j] = F.pad(el, (0, self.img_size - el.shape[1], 0, self.img_size - el.shape[0]))

        return {'in': torch.stack(d_in, dim=0).to(torch.float32) / self.ncolors, 'out': torch.stack(d_out, dim=0).to(torch.float32) / self.ncolors}
    

def collate_fn(list_pairs_seq_target):
    batch_size = len(list_pairs_seq_target)
    
    splits = torch.tensor([list_pairs_seq_target[i]["in"].shape[0] for i in range(batch_size)])

    out = {
        k: torch.cat([list_pairs_seq_target[i][k] for i in range(batch_size)], dim=0)[:, None]
        for k in ["in", "out"]
    }

    out["splits"] = splits
    out["batch_size"] = torch.tensor(batch_size)

    return out
