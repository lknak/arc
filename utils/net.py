import torch
from utils.model_parse import parse_model_config
from utils.create_modules import create_modules

class NetworkInstance(torch.nn.Module):
    def __init__(self, training_paras, name, in_filters):
        super(NetworkInstance, self).__init__()
        self.name = name
        self.module_defs = parse_model_config(training_paras[name]["NETWORK_ARCHITECTURE"])
        print(f"Creating {name} network")
        self.hyperparams, self.module_list, self.sampling_rate, self.feature_map_depth, self.new_added_module_list =  create_modules(self.module_defs, modified_in_filters=in_filters, modified_out_filters=training_paras[name]["FINAL_FEATURES"] if "FINAL_FEATURES" in training_paras[name].keys() else None, prevent_global_maxpool=(not training_paras[name]["GLOBAL_MAXPOOL"]) if "GLOBAL_MAXPOOL" in training_paras[name].keys() else True)

    def forward(self, x):
        return self.module_list(x)

    def get_sampling_rate(self):
        return self.sampling_rate