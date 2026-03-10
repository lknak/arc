import os
import torch
from utils.network import ArcNet
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import random
import datetime
import time
import matplotlib.pyplot as plt
import torch.nn.functional as F


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

class ARCEvaluator:
    def __init__(self, config, weights_path=None, debug=False) -> None:
        
        self.debug = debug
        self.config = config
        self.ncolors = config["ncolors"]
        self.batch_size = self.config["TRAINING"]["batch_size"]
        self.nepochs = self.config["TRAINING"]["nepochs"]
        self.nworkers = self.config["TRAINING"]["nworkers"]
        self.logging_rate = self.config["TRAINING"]["logging_rate"]
        self.regularisation_factor = self.config["TRAINING"]["regularisation_factor"]
        
        self.img_size = self.config['img_size']
        
        self.weights_path = self.config['WEIGHTS_CHECKPOINT'] if weights_path is None else weights_path
        
        assert os.path.exists(self.weights_path), "Weights file not existing!"

        # define writer for tensorboard visualisation
        self.writer = SummaryWriter(self.config['TRAINING_PATH'])

        # https://pytorch.org/docs/stable/notes/randomness.html
        g = torch.Generator()
        g.manual_seed(42)

        # create network
        self.network = ArcNet(config)

        print("loading check point path = {}".format(self.weights_path))

        # device
        self.device = torch.device("cpu")# torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        
        weights = torch.load(self.weights_path, map_location=self.device)
        
        self.network.load_state_dict(weights["model_state_dict"], strict=True)
        
        for p in self.network.parameters():
            p.requires_grad = False


        self.network.to(self.device)

        print("Evaluation initialized")

    def run(self, train_task, test_task):        
        task_data = {
            "in": [torch.tensor(d['input']) for d in train_task],
            "out": [torch.tensor(d['output']) for d in train_task],
            "test_in": [torch.tensor(d['input']) for d in test_task],
            "test_out": [torch.tensor(d['output']) for d in test_task]
        }

        for k in task_data.keys():
            # increase colors by 1 for background padding with 0s
            task_data[k] = [t + 1 for t in task_data[k]]

            for j, el in enumerate(task_data[k]):
                task_data[k][j] = F.pad(el, (0, self.img_size - el.shape[1], 0, self.img_size - el.shape[0]))

            # stack
            task_data[k] = torch.stack(task_data[k], dim=0).to(torch.float32) / self.ncolors
            
            # bring to device
            task_data[k] = task_data[k].to(self.device)[:, None]

        # forward pass
        mu, sigma_inv, out_encodings, out_processed, out_decoded, out_test = self.network.predict(task_data['in'], task_data['out'], task_data['test_in'], deterministic=True)

        if self.debug:
            im = self.draw_batch((torch.cat([task_data['in'], task_data["test_in"]], dim=0)[:, 0] * self.ncolors).to(torch.long), 
                                 (torch.cat([task_data['out'], task_data["test_in"]], dim=0)[:, 0] * self.ncolors).to(torch.long), 
                                    torch.argmax(out_decoded, dim=1))
            plt.imsave(f"submission/{time.time():.3f}".replace('.', '_') + ".png", im)
        out_test = torch.argmax(out_test, dim=1)
        
        out_ims = []
        for i, _ in enumerate(test_task):
            # find min rectangle for data
            for k1 in range(1, self.img_size):
                if torch.sum(out_test[i, :k1, :k1] == 0) > 0:
                    k1 -= 1
                    break
            row_end = k1
            col_end = k1
            for k2 in range(k1+1, self.img_size):
                col_sum = (out_test[i, :k1, :k2] == 0)
                row_sum = (out_test[i, :k2, :k1] == 0)
                if torch.sum(col_sum) == 0:
                    col_end = k2
                if torch.sum(row_sum) == 0:
                    row_end = k2
                else:
                    if torch.sum(col_sum) > 0:
                        break
            out_ims.append(out_test[i, :row_end, :col_end].cpu().numpy() - 1) # minus 1 as invalid is 0
            
        return out_ims

    def draw_batch(self, im_in, im_out, im_pred):
        sz = self.config["img_size"]
        
        in_split = im_in
        out_split = im_out
        pred_split = im_pred

        im = np.ones([(sz + 1) * im_in.shape[0] - 1, (sz + 1) * 4 - 1]) * -1
        
        for j in range(im_in.shape[0]):

            im[j*(sz + 1):(j + 1)*(sz + 1) - 1, (sz + 1) * 0:(sz + 1) * 1 - 1] = in_split[j].cpu().numpy()
            im[j*(sz + 1):(j + 1)*(sz + 1) - 1, (sz + 1) * 1:(sz + 1) * 2 - 1] = out_split[j].cpu().numpy()
            im[j*(sz + 1):(j + 1)*(sz + 1) - 1, (sz + 1) * 2:(sz + 1) * 3 - 1] = pred_split[j].cpu().numpy()
            im[j*(sz + 1):(j + 1)*(sz + 1) - 1, (sz + 1) * 3:(sz + 1) * 4 - 1] = (out_split[j] == pred_split[j]).cpu().numpy()

        return im