import os, json
import argparse
import tqdm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from utils.network import ArcNet
from utils.data import ARCDataset, collate_fn
from utils.tcp_logging import log_dict
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import random
import datetime
import copy
import matplotlib.pyplot as plt

os.environ["NCCL_SOCKET_IFNAME"]="enp6s0"

import ray.train as train
from ray.train import Checkpoint


LOSS_FNS = {
    "MULTILABELSOFTMARGINLOSS": torch.nn.MultiLabelSoftMarginLoss(reduction='none'),
    "CROSSENTROPYLOSS": torch.nn.CrossEntropyLoss(reduction='none')
}

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

class LossMetrics:
    def __init__(self, *mlist) -> None:
        self.mlist = [el for el in mlist]
        self.res = [el for el in mlist]

    def update(self, *args):
        assert len(args) == len(self.mlist)
        for i, el in enumerate(args):
            self.mlist[i] += el
        return self
    
    def reset(self):
        self.mlist = [el for el in self.res]
        return self
    
    def __getitem__(self, idx):
        return self.mlist[idx]

class BetterDict(dict):
    def _update(self, **kwargs) -> dict:
        self.update(kwargs)
        return self
    
class ARCTrainer:
    def __init__(self, config, num_gpus=1) -> None:
        
        self.config = config
        self.num_gpus = num_gpus
        self.ncolors = config["ncolors"]
        self.batch_size = self.config["TRAINING"]["batch_size"]
        self.nepochs = self.config["TRAINING"]["nepochs"]
        self.nworkers = self.config["TRAINING"]["nworkers"]
        self.logging_rate = self.config["TRAINING"]["logging_rate"]
        self.regularisation_factor = self.config["TRAINING"]["regularisation_factor"]
        self.direct_learning = config["DIRECT_LEARNING"]
        self.stages = config["STAGES"]
        
        assert "reconstruction" in self.stages or "task_inference" in self.stages
        
        self.resume_training = os.path.exists(self.config['WEIGHTS_CHECKPOINT'])


        # define writer for tensorboard visualisation
        self.writer = SummaryWriter(self.config['TRAINING_PATH'])

        # load dataset
        train_dataset = ARCDataset(config)
        valid_dataset = ARCDataset(config, is_validation=True)
        print("train dataset length = ", len(train_dataset))
        print("valid dataset length = ", len(valid_dataset))

        # https://pytorch.org/docs/stable/notes/randomness.html
        g = torch.Generator()
        g.manual_seed(42)

        self.train_dataloader = DataLoader(train_dataset, batch_size=self.batch_size,
                                shuffle=True, num_workers=self.nworkers, collate_fn=collate_fn,
                                worker_init_fn=seed_worker, generator=g, drop_last=False)
        
        self.valid_dataloader = DataLoader(valid_dataset, batch_size=self.batch_size,
                                shuffle=False, num_workers=self.nworkers, collate_fn=collate_fn,
                                worker_init_fn=seed_worker, generator=g, drop_last=False)
        
        
        if self.num_gpus > 1:
            self.train_dataloader = train.torch.prepare_data_loader(self.train_dataloader)
            self.valid_dataloader = train.torch.prepare_data_loader(self.valid_dataloader)

        # create network
        self.network = ArcNet(config)
        
        self.device = torch.device('cuda:0' if (torch.cuda.is_available() and self.num_gpus > 0) else 'cpu')

        if self.resume_training:
            print("loading check point path = {}".format(self.config['WEIGHTS_CHECKPOINT']))

            weights = torch.load(self.config['WEIGHTS_CHECKPOINT'], map_location=self.device)

            self.network.load_state_dict(weights["model_state_dict"], strict=True)

        # setup gradients/freezes
        for p in self.network.encoder.parameters():
            p.requires_grad = not self.direct_learning or "reconstruction" in self.stages
        for p in self.network.decoder.parameters():
            p.requires_grad = not self.direct_learning or "reconstruction" in self.stages
        for p in self.network.task_encoder.parameters():
            p.requires_grad = not self.direct_learning or "task_inference" in self.stages
        for p in self.network.task_processor.parameters():
            p.requires_grad = not self.direct_learning or "task_inference" in self.stages
        
        # setup optimizers  
        self.optimizers = {}
        
        for name, net in zip(["FEATURE_EXTRACTION", "DECODER", "TASK_ENCODER", "TASK_PROCESSOR"], [self.network.encoder, self.network.decoder, self.network.task_encoder, self.network.task_processor]):
            
            PARAMS = [
                    {
                        "params": net.parameters(),
                        "lr": self.config[name]["OPTIMIZER"]["LEARNING_RATE"]
                    }
                ]

            if self.config[name]["OPTIMIZER"]["NAME"] == "SGD":
                optim = torch.optim.SGD(PARAMS)
            elif self.config[name]["OPTIMIZER"]["NAME"] == "Adam":
                optim = torch.optim.Adam(PARAMS)
            elif self.config[name]["OPTIMIZER"]["NAME"] == "AdamW":
                optim = torch.optim.AdamW(PARAMS)
            else:
                raise AttributeError("No known optimizer given!")

            self.optimizers[name] = {"OPTIMIZER": optim}
            
            # scheduler
            if "SCHEDULER" in self.config[name]["OPTIMIZER"].keys():
                scheduler_params = BetterDict(step_size=5, gamma=0.5)
                scheduler = torch.optim.lr_scheduler.StepLR(optim, scheduler_params._update(**self.config[name]["OPTIMIZER"]["SCHEDULER"]))
                self.optimizers[name]["SCHEDULER"] = scheduler
            
        
        if self.num_gpus == 1:
            self.network = self.network.to(self.device)
        elif self.num_gpus > 1:
            self.network = train.torch.prepare_model(self.network)

        self.loss = LOSS_FNS[self.config["TRAINING"]["loss_fn"].upper()]

        # Overwrite parameters for new training params
        self.config['WEIGHTS_CHECKPOINT'] = os.path.join(self.config["TRAINING_PATH"], "networks", f"best_val.pt")
        with open(os.path.join(self.config['TRAINING_PATH'], 'training_settings.json'), "w") as outfile:
            json.dump(self.config, outfile, indent=4)
        
        self.start_epoch = 0
        if self.resume_training:
            self.start_epoch = weights["epoch"]
            
            for name, d in self.optimizers.items():
                d["OPTIMIZER"].load_state_dict(weights["optimizer_state_dict"][name])

        print("TRAINING INITIALIZATION DONE")

    def run(self, start_epoch=None, num_epochs=None):
        
        print("\nStart training worker " + (str(train.get_context().get_world_rank()) if self.num_gpus > 1 else "0"))

        t_start = datetime.datetime.now()
        
        num_epochs = self.nepochs if num_epochs is None else num_epochs
        start_epoch = self.start_epoch if start_epoch is None else start_epoch

        best_val_loss = np.inf
        
        step_id = 0

        for epoch in range(start_epoch, num_epochs):  # loop over the dataset multiple times

            running_tloss = LossMetrics(0.0, 0.0, 0.0, 0.0)
            running_mini_bloss = LossMetrics(0.0, 0.0, 0.0, 0.0)

            for i_batch, sample_batched in tqdm.tqdm(enumerate(self.train_dataloader), total=len(self.train_dataloader), desc=f"[{epoch+1}/{num_epochs}] Training batches ...", disable=(self.num_gpus>1)):
                # use actual number of samples for logging
                step_id += sample_batched["batch_size"].item()
                
                # zero the parameter gradients
                # see https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html
                # Setting gradient to None has a slightly different numerical behavior than setting it to zero, 
                # for more details refer to the documentation.
                # Alternatively, starting from PyTorch 1.7, call model or optimizer.zero_grad(set_to_none=True).
                for _, d in self.optimizers.items():
                    d["OPTIMIZER"].zero_grad(set_to_none=True)

                reconstruction_loss, features_loss, reg_loss, total_loss = self.calc_loss(sample_batched)

                # backprop
                total_loss.backward()
                for _, d in self.optimizers.items():
                    d["OPTIMIZER"].step()

                # logging
                running_tloss.update(reconstruction_loss.item(), features_loss.item(), reg_loss.item(), total_loss.item())

                if self.logging_rate > 0:
                    running_mini_bloss.update(reconstruction_loss.item(), features_loss.item(), reg_loss.item(), total_loss.item())

                    if (i_batch + 1) % self.logging_rate == 0:

                        # ...log the running loss
                        self.writer.add_scalar('per_minibatches/loss/reconstruction',   running_mini_bloss[0] / self.logging_rate, step_id)
                        self.writer.add_scalar('per_minibatches/loss/features',         running_mini_bloss[1] / self.logging_rate, step_id)
                        self.writer.add_scalar('per_minibatches/loss/regularisation',   running_mini_bloss[2] / self.logging_rate, step_id)
                        self.writer.add_scalar('per_minibatches/loss/total',            running_mini_bloss[3] / self.logging_rate, step_id)

                        running_mini_bloss.reset()

            self.network.eval()
            running_vloss = LossMetrics(0.0, 0.0, 0.0, 0.0)
            for i, vdata in enumerate(self.valid_dataloader):
                with torch.no_grad():
                    if i == 0:
                        reconstruction_loss, features_loss, reg_loss, total_loss, ims = self.calc_loss(vdata, draw_img=True, deterministic=True)
                    else:
                        reconstruction_loss, features_loss, reg_loss, total_loss= self.calc_loss(vdata, deterministic=True)
                running_vloss.update(reconstruction_loss.item(), features_loss.item(), reg_loss.item(), total_loss.item())
            self.network.train()
                    
            avg_vloss = running_vloss[3] / len(self.valid_dataloader)
            avg_tloss = running_tloss[3] / len(self.train_dataloader)

            print(f'[{epoch + 1} : {datetime.datetime.now() - t_start}] train_loss: {avg_tloss:.4f} validation_loss: {avg_vloss:.4f}')

            self.writer.add_scalar('per_epoch/training/loss/reconstruction', running_tloss[0] / len(self.train_dataloader),   epoch +1)
            self.writer.add_scalar('per_epoch/training/loss/features',       running_tloss[1] / len(self.train_dataloader),   epoch +1)
            self.writer.add_scalar('per_epoch/training/loss/regularisation', running_tloss[2] / len(self.train_dataloader),   epoch +1)
            self.writer.add_scalar('per_epoch/training/loss/total',          running_tloss[3] / len(self.train_dataloader),   epoch +1)

            self.writer.add_scalar('per_epoch/validation/loss/reconstruction', running_vloss[0] / len(self.valid_dataloader), epoch +1)
            self.writer.add_scalar('per_epoch/validation/loss/features',       running_vloss[1] / len(self.valid_dataloader), epoch +1)
            self.writer.add_scalar('per_epoch/validation/loss/regularisation', running_vloss[2] / len(self.valid_dataloader), epoch +1)
            self.writer.add_scalar('per_epoch/validation/loss/total',          running_vloss[3] / len(self.valid_dataloader), epoch +1)

            fig, axs = plt.subplots(3, 3)

            for i in range(min(9, len(ims))):
                axs[i // 3, i % 3].imshow(ims[i], vmin=-1, vmax=10)

            self.writer.add_figure("validation/prediction", fig, epoch + 1)
            
            empty_im = np.ones([5, (self.config['img_size'] + 1) * 6 - 1]) * -1
            plt.imsave(os.path.join(self.config["TRAINING_PATH"], 'images', f'ep_{epoch:0>3}.png'), 
                       np.concatenate([el for im in ims[:10] for el in [im, empty_im]][:-1], axis=0))

            self.writer.flush()
            
            if self.num_gpus > 1:
                # tcp logging
                metric_dict = {
                    'training_loss_reconstruction': running_tloss[0] / len(self.train_dataloader),
                    'training_loss_features':       running_tloss[1] / len(self.train_dataloader),
                    'training_loss_regularisation': running_tloss[2] / len(self.train_dataloader),
                    'training_loss_total':          running_tloss[3] / len(self.train_dataloader),

                    'validation_loss_reconstruction': running_vloss[0] / len(self.valid_dataloader),
                    'validation_loss_features':       running_vloss[1] / len(self.valid_dataloader),
                    'validation_loss_regularisation': running_vloss[2] / len(self.valid_dataloader),
                    'validation_loss_total':          running_vloss[3] / len(self.valid_dataloader),
                }
                avg_vloss = log_dict(self.config["LOGGING_HOST"], self.config["LOGGING_PORT"], metric_dict)["validation/loss/total"]
                
                train.report(dict(validation_loss=avg_vloss, training_loss=avg_tloss, best_val=best_val_loss))
            
            MODEL_PATH = os.path.join(self.config['TRAINING_PATH'], '{}/epoch_{:0>2}.pt'.format('networks', epoch + 1))
            
            torch.save({
                        'epoch': epoch + 1,
                        'model_state_dict': self.network.state_dict(),
                        'optimizer_state_dict': {name: d["OPTIMIZER"].state_dict() for name, d in self.optimizers.items()},
                        'loss': total_loss
                        }, MODEL_PATH)
            
            if avg_vloss < best_val_loss:
                best_val_loss = avg_vloss
                torch.save({
                        'epoch': epoch + 1,
                        'model_state_dict': self.network.state_dict(),
                        'optimizer_state_dict': {name: d["OPTIMIZER"].state_dict() for name, d in self.optimizers.items()},
                        'loss': total_loss
                }, os.path.join(self.config['TRAINING_PATH'], '{}/best_val.pt'.format('networks', epoch + 1)))
            
            # step scheduler
            for _, d in self.optimizers.items():
                if "SCHEDULER" in d.keys():
                    # step scheduler
                    d["SCHEDULER"].step()
        
        if torch.cuda.is_available() and self.num_gpus > 1:
            torch.cuda.synchronize()
        print('Finished Training\n')

        hyparas = copy.deepcopy(self.config)
        for key in hyparas.keys():
            if hyparas[key] is not None and not isinstance(hyparas[key], (str, int, float, bool)):
                hyparas[key] = str(hyparas[key])

        loss_dict = {}
        loss_dict["training/per_epoch/loss"] = avg_tloss
        loss_dict["validation/per_epoch/loss"] = avg_vloss

        self.writer.add_hparams(hparam_dict = hyparas, metric_dict = loss_dict)
        self.writer.close()


    def bring_to_device(self, sample_batched: dict):
        for k in sample_batched.keys():
            sample_batched[k] = sample_batched[k].to(self.device)

    def calc_loss(self, sample_batched, draw_img=False, deterministic=False):

        # bring to device
        if self.num_gpus == 1: self.bring_to_device(sample_batched)
        
        # forward pass
        mu, sigma_inv, out_encodings, out_processed, out_decoded, in_decoded, processed_decoded, features_outs = self.network(sample_batched['in'], sample_batched['out'], sample_batched['splits'], deterministic=deterministic)

        # reconstruction loss
        in_colors = (sample_batched['in'][:, 0] * self.ncolors).to(torch.long)
        out_colors = (sample_batched['out'][:, 0] * self.ncolors).to(torch.long)
        
        if self.direct_learning:
            pred = torch.cat([out_decoded, in_decoded], dim=0)
            targ = torch.cat([out_colors, in_colors], dim=0)
        else:
            pred = processed_decoded
            targ = out_colors

        if isinstance(self.loss, torch.nn.MultiLabelSoftMarginLoss):
            prediction = pred.permute(0,2,3,1).reshape(-1, self.ncolors+1)
            target = F.one_hot(targ, num_classes=(self.ncolors+1)).view(-1, self.ncolors+1)
        else:
            prediction = pred
            target = targ
        
        reconstruction_loss = torch.mean(self.loss(prediction, target))
        
        features_loss = torch.zeros([1], dtype=torch.float32, device=self.device)
        if self.direct_learning:
            features_loss = torch.mean((features_outs - out_processed) ** 2)

        # regularisation, mean 0 sigma 1 (thus sigma_inv also 1)
        reg_loss = torch.mean((0 - mu) ** 2 + (1 - sigma_inv) ** 2)

        total_loss = reconstruction_loss + features_loss + reg_loss * self.regularisation_factor

        if not draw_img:
            return reconstruction_loss, features_loss, reg_loss, total_loss
        else:
            ims = self.draw_batch(in_colors, 
                                  out_colors, 
                                  torch.argmax(in_decoded, dim=1), 
                                  torch.argmax(out_decoded, dim=1), 
                                  torch.argmax(processed_decoded, dim=1), 
                                  sample_batched['splits'])
            return reconstruction_loss, features_loss, reg_loss, total_loss, ims


    def draw_batch(self, im_in, im_out, in_rec, out_rec, proc_pred, splits):
        sz = self.config["img_size"]
        c_from = 0
        out_ims = []
        for i, c_off in enumerate(splits):
            c_to = c_from + c_off
            in_split = im_in[c_from:c_to]
            out_split = im_out[c_from:c_to]
            inrec_split = in_rec[c_from:c_to]
            outrec_split = out_rec[c_from:c_to]
            proc_split = proc_pred[c_from:c_to]

            im = np.ones([(sz + 1) * c_off.item() - 1, (sz + 1) * 6 - 1]) * -1
            
            for j in range(c_off):

                im[j*(sz + 1):(j + 1)*(sz + 1) - 1, (sz + 1) * 0:(sz + 1) * 1 - 1] = in_split[j].cpu().numpy()
                im[j*(sz + 1):(j + 1)*(sz + 1) - 1, (sz + 1) * 1:(sz + 1) * 2 - 1] = inrec_split[j].cpu().numpy()
                im[j*(sz + 1):(j + 1)*(sz + 1) - 1, (sz + 1) * 2:(sz + 1) * 3 - 1] = out_split[j].cpu().numpy()
                im[j*(sz + 1):(j + 1)*(sz + 1) - 1, (sz + 1) * 3:(sz + 1) * 4 - 1] = outrec_split[j].cpu().numpy()
                
                im[j*(sz + 1):(j + 1)*(sz + 1) - 1, (sz + 1) * 4:(sz + 1) * 5 - 1] = proc_split[j].cpu().numpy()
                im[j*(sz + 1):(j + 1)*(sz + 1) - 1, (sz + 1) * 5:(sz + 1) * 6 - 1] = (out_split[j] == proc_split[j]).cpu().numpy()

            out_ims.append(im)
            
            c_from = c_to
        return out_ims