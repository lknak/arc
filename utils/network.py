import torch
from utils.net import NetworkInstance

class ArcNet(torch.nn.Module):
    def __init__(self, config) -> None:

        super(ArcNet, self).__init__()

        self.config = config
        
        self.direct_learning = config["DIRECT_LEARNING"]

        self.encoder = NetworkInstance(config, "FEATURE_EXTRACTION", 1)
        self.decoder = NetworkInstance(config, "DECODER", self.encoder.feature_map_depth)
        
        config["TASK_ENCODER"]["FINAL_FEATURES"] = self.encoder.feature_map_depth * 2
        self.task_encoder = NetworkInstance(config, "TASK_ENCODER", self.encoder.feature_map_depth * 2)

        config["TASK_PROCESSOR"]["FINAL_FEATURES"] = self.encoder.feature_map_depth
        self.task_processor = NetworkInstance(config, "TASK_PROCESSOR", self.encoder.feature_map_depth * 2)
        
    def forward(self, ins, outs, splits, deterministic=False):
        x = torch.cat([ins, outs], dim=0)

        features = self.encoder(x)

        features_ins, features_outs = torch.split(features, ins.shape[0], dim=0)

        task_encodings = self.task_encoder(torch.cat([features_ins, features_outs], dim=1).view(ins.shape[0], -1).detach())
        # we define the network output as the inverse of sigma instead of sigma for computational stability (no 1/sigma needed)
        # the latent dimensions are assumed to be independent, thus we predict only the diagonal matrix for the gaussians
        mu, sigma_inv = torch.split(task_encodings, self.encoder.feature_map_depth, dim=1)
        sigma_inv = torch.exp(sigma_inv)
        # prepare computations
        mu_t_sigma = sigma_inv * mu

        c_from = 0
        test_task_encodings = []
        for i, c_off in enumerate(splits):
            c_to = c_from + c_off
            mu_t_sigma_split = mu_t_sigma[c_from:c_to]
            sigma_inv_split = sigma_inv[c_from:c_to]
            inds = torch.arange(c_off, dtype=torch.long)
            for j in range(c_off):
                # product of multiple gaussians
                # https://math.stackexchange.com/a/4415122
                # diagonal matrices inverse is just 1 / sigma
                sigma_combined = 1 / torch.sum(sigma_inv_split[inds!=j], dim=0)
                mu_combined = sigma_combined * torch.sum(mu_t_sigma_split[inds!=j], dim=0)
                if deterministic:
                    latent_vec = mu_combined
                else:
                    latent_vec = mu_combined + torch.randn_like(sigma_combined) * sigma_combined
                test_task_encodings.append(latent_vec)
            
            c_from = c_to
        
        test_task_encodings = torch.stack(test_task_encodings, dim=0)

        out_processed = self.task_processor(torch.cat([features_ins.view(ins.shape[0], -1).detach(), test_task_encodings], dim=1))
        
        in_decoded = None
        out_decoded = None
        out_processed_in = out_processed
        
        if self.direct_learning:
            in_decoded = self.decoder(features_ins)
            out_decoded = self.decoder(features_outs)
            out_processed_in = out_processed.detach()

        processed_decoded = self.decoder(out_processed_in.view(ins.shape[0], -1, 1, 1))

        return mu, sigma_inv, test_task_encodings, out_processed, out_decoded, in_decoded, processed_decoded, features_outs[..., 0, 0]


    def predict(self, ins, outs, test_ins, deterministic=True):
        x = torch.cat([torch.cat([ins, test_ins], dim=0), torch.cat([outs, test_ins], dim=0)], dim=0)

        features = self.encoder(x)

        features_ins, features_outs = torch.split(features, ins.shape[0] + test_ins.shape[0], dim=0)

        task_encodings = self.task_encoder(torch.cat([features_ins, features_outs], dim=1).view(ins.shape[0] + test_ins.shape[0], -1))
        # we define the network output as the inverse of sigma instead of sigma for computational stability (no 1/sigma needed)
        # the latent dimensions are assumed to be independent, thus we predict only the diagonal matrix for the gaussians
        mu, sigma_inv = torch.split(task_encodings, self.encoder.feature_map_depth, dim=1)
        sigma_inv = torch.exp(sigma_inv)
        # prepare computations
        mu_t_sigma = sigma_inv * mu
        
        # product of multiple gaussians
        # https://math.stackexchange.com/a/4415122
        # diagonal matrices inverse is just 1 / sigma
        sigma_combined = 1 / torch.sum(sigma_inv[:ins.shape[0]], dim=0)
        mu_combined = sigma_combined * torch.sum(mu_t_sigma[:ins.shape[0]], dim=0)
        if deterministic:
            latent_vec = mu_combined
        else:
            latent_vec = mu_combined + torch.randn_like(sigma_combined) * sigma_combined

        out_processed = self.task_processor(torch.cat([features_ins.view(ins.shape[0] + test_ins.shape[0], -1), torch.tile(latent_vec[None], [ins.shape[0] + test_ins.shape[0], 1])], dim=1))

        processed_decoded = self.decoder(out_processed.view(ins.shape[0] + test_ins.shape[0], -1, 1, 1))

        return mu, sigma_inv, latent_vec, out_processed, processed_decoded, processed_decoded[ins.shape[0]:]
