import copy
import numpy as np

def parse_model_config(network_params):
    return build_model_config(network_params)

TEMPLATES = {
    "convolutional": {"normalization_type":None, "filters":32, "size":1, "stride":1, "activation":"leaky", "activation_before":False, "groups": 1},
    "maxpool": {"size":2, "stride":2},
    "ResidualModule": {"mode": "add"},
    "PathModule": {"num_paths":2, "reduction_filters":16, "mode":"cat", "module":"DenseModule", "init_filters":-1, "num_layers":3, "growth":16, "normalization_type":None, "size":3, "stride":1, "pad":1, "activation":"leaky", "activation_before":False, "groups":1, "width": 4},
    "DenseModule": {"module":"convolutional", "init_filters":-1, "num_layers":3, "growth":16, "mode": "cat", "normalization_type":None, "size":3, "stride":1, "pad":1, "activation":"leaky", "activation_before":False, "groups":1, "width": 1},
    "global_max_pool": {},
    "interpolation": {"factor": 0.5},
    "transposed_conv": {"normalization_type":None, "filters":32, "size":2, "stride":2, "activation":"leaky", "activation_before":False},
    "linear": {"normalization_type":None, "out_features":32, "activation":"leaky", "activation_before":False},
}

def update_template(k, update_dict=None) -> dict:
    d = copy.deepcopy(TEMPLATES[k])
    d["type"] = k
    if update_dict is not None:
        d.update(update_dict)
    return d

def log_factor(current_filters, factor):
    return current_filters * factor #2 ** ((-(1 - factor) * int(np.log2(current_filters))) if factor <= 1 else factor)

def build_model_config(params):

    print(params)

    module_defs = []
    # In channels will be overwritten during network creation
    module_defs.append({"channels": 1})

    if "first_conv" in params.keys():
        if params["first_conv"]["pooling"] is not None and not params["first_conv"]["pooling"]:
            module_defs.append(update_template("interpolation"))

        if params["first_conv"]["active"]:
            module_defs.append(update_template("convolutional", params["first_conv"]))

        if params["first_conv"]["pooling"] is not None and params["first_conv"]["pooling"]:
            module_defs.append(update_template("maxpool"))
    
    backbone_params = params["backbone"]

    if "layers_modules_comb" in backbone_params.keys():
        for i in range(backbone_params["layers_modules_comb"][0]):

            if backbone_params["type"] == "convolutional":
                module_defs.append(update_template("convolutional", {"filters": lambda cf: log_factor(cf, backbone_params["growth_factor"]), "activation": "linear"}))
                
            if backbone_params["maxpools"][i] and not (i == 0 and params["first_conv"]["pooling"] is not None and not params["first_conv"]["active"]):
                module_defs.append(update_template("maxpool"))
            module_defs.append(update_template("ResidualModule", {"mode": backbone_params["residuals"][i]}))

            if backbone_params["type"] == "PathModule":
                module_defs.append(update_template("PathModule", {"num_paths": backbone_params["layers_modules_comb"][1], "reduction_filters": lambda cf: log_factor(cf, backbone_params["reduction_factor"]), "num_layers": backbone_params["layers_modules_comb"][2], "growth": lambda cf: log_factor(log_factor(cf, backbone_params["reduction_factor"]), backbone_params["growth_factor"])}))
            elif backbone_params["type"] == "DenseModule":
                module_defs.append(update_template("DenseModule", {"init_filters": lambda cf: log_factor(cf, backbone_params["growth_factor"]), "num_layers": backbone_params["layers_modules_comb"][2], "growth": lambda cf: log_factor(cf, backbone_params["growth_factor"]), "out_filters": lambda cf: cf}))
            elif backbone_params["type"] == "convolutional":
                module_defs.append(update_template("convolutional", {"filters": lambda cf: cf, "activation": "leaky"}))
    else:
        for d in backbone_params["layers"]:
            if len(d) > 0: module_defs.append(update_template(d["type"], d))

    if not "convolutional" in params.keys() or params["convolutional"]:
        # Global maxpool will be overwritten in case prevented by training params
        module_defs.append(update_template("global_max_pool"))

        # The number of last filters will be overwritten during network creation
        module_defs.append(update_template("convolutional", {"filters": 1, "size":1, "normalization_type":None, "activation": params["out_activation"], "activation_before":False}))
    else:
        module_defs.append(update_template("linear", {"out_features":1, "normalization_type": None, "activation": params["out_activation"], "activation_before":False}))

    print("after creation", module_defs)

    return module_defs