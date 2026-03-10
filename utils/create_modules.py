import torch
import torch.nn as nn
from collections import OrderedDict
import types


def normalization_layer(type_name, filters, module_i, dim2=True):
    if type_name == "batch":
        return (f"batch_norm_{module_i}", nn.BatchNorm2d(filters) if dim2 else nn.BatchNorm1d(filters))
    elif type_name == "group":
        return (f"group_norm_{module_i}", nn.GroupNorm(filters//8, filters))
    elif type_name == "instance":
        return (f"instance_norm_{module_i}", nn.InstanceNorm2d(filters) if dim2 else nn.InstanceNorm1d(filters))
    else:
        raise NotImplementedError(f"Normalization method {type_name} currently not supported")
        

class GlobalMaxPool(nn.Module):
    """ Custom GlobalMaxPool layer """
    def __init__(self, dims=(2, 3)):
        super().__init__()
        self.dims = dims

    def forward(self, x):
        for d in self.dims:
            x = x.max(dim=d, keepdim=True)[0]
        return x

class InterpolateModule(nn.Module):
    """ Custom Interpolation layer """
    def __init__(self, factor=0.5):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        return torch.nn.functional.interpolate(x, scale_factor=self.factor, mode='nearest')

class ResidualModule(nn.Module):
    """ Custom Residual module """
    def __init__(self, module_def, module_i=-1, in_channels=-1, module=None):
        super().__init__()
        self.module = nn.Sequential() if module is None else module
        self.in_channels = in_channels
        mode = module_def["mode"].split(":")[0]
        self.forward_ = self.mode_cat if mode == "cat" else (self.mode_add if mode == "add" else self.mode_mean)
    
    def append(self, mod):
        self.module.append(mod)
        
    def mode_cat(self, x):
        return torch.cat([x, self.module(x)], dim=1)
    
    def mode_add(self, x):
        return x + self.module(x)

    def mode_mean(self, x):
        return (x + self.module(x)) / 2

    def forward(self, x):
        return self.forward_(x)
        


class DenseModule(nn.Module):
    """ Custom DenseBlock module """
    def __init__(self, module_def, module_i, in_channels, module=None):
        super().__init__()

        num_layers = int(module_def["num_layers"])
        growth = int(module_def["growth"])
        width = int(module_def["width"])
        module = conv2d_bn if module is None else module

        init_filters = int(module_def["init_filters"]) if int(module_def["init_filters"]) > 0 else in_channels
        if int(module_def["init_filters"]) > 0:
            self.module = nn.Sequential(
                conv2d_bn({"normalization_type": module_def["normalization_type"], "filters": init_filters, "size": 1, "stride": 1, "activation": module_def["activation"], "activation_before": int(module_def["activation_before"]) if "activation_before" in module_def.keys() else 0}, f"{module_i}_0", in_channels)
            )
        else:
            self.module = nn.Sequential()
        
        module_def["filters"] = growth
        for i in range(num_layers):
            self.module.append(
                ResidualModule(
                    {"mode": "cat"},
                    module=nn.Sequential(
                        *(([] if (growth == init_filters and i == 0 or growth*i+init_filters <= (growth * width)) else [conv2d_bn({"normalization_type": module_def["normalization_type"], "filters": growth * width, "size": 1, "stride": 1, "activation": module_def["activation"], "activation_before": int(module_def["activation_before"]) if "activation_before" in module_def.keys() else 0}, f"{module_i}_{i+1}_0", growth*i+init_filters)]) +
                           [module(module_def, f"{module_i}_{i+1}_1", (min([growth*i+init_filters, growth * width])))])
                    )
                )
            )
        
        # make sure output_filters = input_filters
        if "out_filters" in module_def.keys() and int(module_def["out_filters"]) > 0:
            self.module.append(conv2d_bn({"normalization_type": module_def["normalization_type"], "filters": int(module_def["out_filters"]), "size": 1, "stride": 1, "activation": module_def["activation"], "activation_before": int(module_def["activation_before"]) if "activation_before" in module_def.keys() else 0}, f"{module_i}_{num_layers+1}", growth * num_layers + init_filters))
            self.out_filters = int(module_def["out_filters"])
        else:
            self.out_filters = growth * num_layers + init_filters

    def forward(self, x):
        return self.module(x)


class PathModule(nn.Module):
    """ Custom parallel Pathsways in network module """
    def __init__(self, module, module_def, module_i, in_channels):
        super().__init__()
        
        num_paths = int(module_def["num_paths"])
        reduction_filters = int(module_def["reduction_filters"])
        
        assert module_def["out_mode"] == "1" or in_channels % num_paths == 0, "Either outmode must be 1 or in in channels must be divisible by num paths"

        if reduction_filters > 0:
            self.module_list = nn.ModuleList(nn.Sequential(conv2d_bn({"normalization_type": module_def["normalization_type"], "filters": reduction_filters, "size": 1, "stride": 1, "activation": module_def["activation"], "activation_before": int(module_def["activation_before"]) if "activation_before" in module_def.keys() else 0}, f"{module_i}_{i}", in_channels)) for i in range(num_paths))
        else:
            self.module_list = nn.ModuleList(nn.Sequential() for _ in range(num_paths))
            reduction_filters = in_channels

        for i in range(num_paths):
            self.module_list[i].append(module(module_def, f"{module_i}_{i}", reduction_filters))

        self.modify_out = ("out_mode" not in module_def.keys() or module_def["out_mode"] != "1")
        if self.modify_out:
            out_list = [(self.module_list[i][-1].out_filters if isinstance(self.module_list[i][-1], DenseModule) else int(module_def["filters"])) for i in range(num_paths)]
            self.module_list.append(conv2d_bn({"normalization_type": module_def["normalization_type"], "filters": in_channels, "size": 1, "stride": 1, "activation":  "linear", "activation_before": int(module_def["activation_before"]) if "activation_before" in module_def.keys() else 0}, f"{module_i}_{i+1}", sum(out_list) if module_def["mode"] == "cat" else out_list[0]))
        
        out_channels = in_channels if self.modify_out else (self.module_list[0][-1].out_filters if hasattr(self.module_list[0][-1], "out_filters") else int(module_def["filters"])) * (num_paths if module_def["mode"] == "cat" else 1)
        self.out_filters = out_channels# if module_def["mode"] == "add" else out_channels * num_paths
        self.forward_ = self.mode_cat if module_def["mode"] == "cat" else (self.mode_add if module_def["mode"] == "add" else self.mode_mean)
    
    def predict(self, x):
        return list(map(lambda y: y(x), self.module_list[:-1] if self.modify_out else self.module_list))
    
    def mode_cat(self, x):
        return torch.cat(self.predict(x), dim=1)
    
    def mode_add(self, x):
        return torch.sum(torch.stack(self.predict(x), dim=-1), dim=-1)
    
    def mode_mean(self, x):
        return torch.mean(torch.stack(self.predict(x), dim=-1), dim=-1)

    def forward(self, x):
        if self.modify_out:
            return self.module_list[-1](self.forward_(x))
        else:
            return self.forward_(x)


def get_activation(activation):
    if activation == "softmax":
        return nn.Softmax()
    elif activation == "relu":
        return nn.ReLU()
    elif activation == "gelu":
        return nn.GELU()
    elif activation == "sigmoid":
        return nn.Sigmoid()
    elif activation == "leaky":
        return nn.LeakyReLU(0.1)
    elif activation == "softmax":
        return nn.Softmax(dim=1)
    elif activation == "logsoftmax":
        return nn.LogSoftmax(dim=1)
    elif activation == "linear":
        return nn.Sequential()
    else:
        raise NotImplementedError("this nonlinear activation {} is not implemented.".format(activation))

def conv2d_bn(module_def, module_i, in_channels):
    modules = nn.Sequential()
    bn = module_def["normalization_type"] is not None
    reversed_ = int(module_def["activation_before"]) if "activation_before" in module_def.keys() else 0
    filters = int(module_def["filters"])
    kernel_size = int(module_def["size"])
    dilation = int(module_def["dilation"]) if "dilation" in module_def.keys() else 1
    groups = min([(int(module_def["groups"]) if in_channels % int(module_def["groups"]) == 0 else in_channels) if "groups" in module_def.keys() else 1, in_channels])
    
    pad = (kernel_size - 1) // 2

    stride=int(module_def["stride"])

    def add_act():
        modules.add_module(f"{module_def['activation']}_activation_{module_i}", get_activation(module_def['activation']))
    
    if module_def['activation'] != "linear" and reversed_: add_act()

    modules.add_module(
        f"conv_{module_i}",
        nn.Conv2d(
            in_channels=in_channels,
            out_channels=filters if groups == 1 else groups,
            kernel_size=kernel_size,
            stride=stride,
            padding=pad,
            dilation=dilation, 
            groups=groups,
            bias=not bn,
        ),
    )
    
    if groups > 1:
        modules.add_module(
            f"conv_{module_i}_dw",
            nn.Conv2d(
                in_channels=groups,
                out_channels=filters,
                kernel_size=1,
                stride=1,
                padding=0,
                dilation=1, 
                groups=1,
                bias=not bn,
            ),
        )
    
    if module_def['activation'] != "linear" and not reversed_: add_act()
    if bn:
        modules.add_module(*normalization_layer(module_def["normalization_type"], filters, module_i))

    return modules

def transposed_conv2d_bn(module_def, module_i, in_channels):
    modules = nn.Sequential()
    bn = module_def["normalization_type"] is not None
    reversed_ = int(module_def["activation_before"]) if "activation_before" in module_def.keys() else 0
    filters = int(module_def["filters"])
    kernel_size = int(module_def["size"])
    stride=int(module_def["stride"])
    
    pad = (kernel_size - stride) // 2

    def add_act():
        modules.add_module(f"{module_def['activation']}_activation_{module_i}", get_activation(module_def['activation']))
    
    if module_def['activation'] != "linear" and reversed_: add_act()

    modules.add_module(
        f"tconv_{module_i}",
        nn.ConvTranspose2d(
            in_channels=in_channels,
            out_channels=filters,
            kernel_size=kernel_size,
            stride=stride,
            padding=pad,
            bias=not bn,
        ),
    )

    if module_def['activation'] != "linear" and not reversed_: add_act()
    if bn:
        modules.add_module(*normalization_layer(module_def["normalization_type"], filters, module_i))

    return modules

def linear_layer(module_def, module_i, in_features):

    modules = nn.Sequential()
    out_features = int(module_def["out_features"])
    bn = module_def["normalization_type"] is not None
    bias = not bn
    reversed_ = int(module_def["activation_before"]) if "activation_before" in module_def.keys() else 0

    def add_act():
        modules.add_module(f"{module_def['activation']}_activation_{module_i}", get_activation(module_def['activation']))
    if module_def['activation'] != "linear" and reversed_: add_act()

    modules.add_module(f"linear_{module_i}", nn.Linear(in_features=in_features, out_features=out_features, bias=bias))

    if module_def['activation'] != "linear" and not reversed_: add_act()
    if bn:
        modules.add_module(*normalization_layer(module_def["normalization_type"], out_features, module_i, dim2=False))

    return modules

def maxpool_layer(module_def, module_i, in_channels):

    modules = nn.Sequential()

    kernel_size = int(module_def["size"])
    stride = int(module_def["stride"])
    if kernel_size == 2 and stride == 1:
        modules.add_module(f"_debug_padding_{module_i}", nn.ZeroPad2d((0, 1, 0, 1)))
    maxpool = nn.MaxPool2d(kernel_size=kernel_size, stride=stride, padding=0)
    modules.add_module(f"maxpool_{module_i}", maxpool)

    if "convolution" in module_def.keys() and module_def["convolution"]:
        modules.add_module(
            f"conv_{module_i}",
            conv2d_bn({"normalization_type": module_def["normalization_type"] if "normalization_type" in module_def.keys() else None, "filters": in_channels, "size": 1, "stride": 1, "activation": "linear"}, 
                        f"conv_{module_i}", 
                        in_channels
            )
        )

    return modules

def create_modules(module_defs, is_darknet53=False, modified_in_filters=None, modified_out_filters=None, prevent_global_maxpool=False):
    """
    Constructs module list of layer blocks from module configuration in module_defs
    """
    hyperparams = module_defs.pop(0)
    
    sampling_rate = 1
    output_filters = [int(hyperparams["channels"])]
    module_list = nn.Sequential()
    new_added_module_list = nn.Sequential()
    current_module_list = module_list
    is_using_new_added_module_list = False

    mod_dict = {"DenseModule": DenseModule, "convolutional": conv2d_bn, "transposed_conv": transposed_conv2d_bn}

    residual = []
    
    # Module return structure:
    # (module, sampling rate, residual_type)
    mod_map = {
        "ResidualModule": lambda module_def, module_i, output_filters: (ResidualModule(module_def, module_i, output_filters[-1]), sampling_rate),
        "PathModule"    : lambda module_def, module_i, output_filters: (PathModule(mod_dict[module_def["module"]], module_def, module_i, output_filters[-1]), sampling_rate),
        "DenseModule"   : lambda module_def, module_i, output_filters: (DenseModule(module_def, module_i, output_filters[-1], mod_dict[module_def["module"]]), sampling_rate),
        "convolutional" : lambda module_def, module_i, output_filters: (conv2d_bn(module_def, module_i, output_filters[-1]), sampling_rate * int(module_def["stride"])),
        "linear"        : lambda module_def, module_i, output_filters: (linear_layer(module_def, module_i, output_filters[-1]), sampling_rate),
        "dropout"       : lambda module_def, module_i, output_filters: (nn.Sequential(OrderedDict([(f"dropout_{module_i}", nn.Dropout(p=float(module_def["p"])))])), sampling_rate),
        "maxpool"       : lambda module_def, module_i, output_filters: (maxpool_layer(module_def, module_i, output_filters[-1]), sampling_rate * int(module_def["stride"])),
        "global_max_pool"   : lambda module_def, module_i, output_filters: (nn.Sequential(OrderedDict([(f"global_max_pool_{module_i}", GlobalMaxPool(dims=[2, 3]))])), -1),
        "interpolation"   : lambda module_def, module_i, output_filters: (nn.Sequential(OrderedDict([(f"interpolation_{module_i}", InterpolateModule(factor=float(module_def["factor"])))])), int(sampling_rate / float(module_def["factor"]))),
        "upsample"      : lambda module_def, module_i, output_filters: (nn.Sequential(OrderedDict([f"upsample_{module_i}", Upsample(scale_factor=int(module_def["stride"]), mode="nearest")])), sampling_rate),
        "transposed_conv" : lambda module_def, module_i, output_filters: (transposed_conv2d_bn(module_def, module_i, output_filters[-1]), sampling_rate * int(module_def["stride"])),
    }
    
    for module_i, module_def in enumerate(module_defs):

        if module_def["type"] in mod_map.keys():

            if modified_in_filters is not None and module_i == 0:
                # assert module_def["type"] in ["convolutional", "interpolation", "maxpool"], "Custom filters currently only supported for convolutions!"
                print(f"*** MODIFYING input_filters from {output_filters[0]} to {modified_in_filters} ***")
                output_filters[0] = modified_in_filters
                hyperparams["channels"] = modified_in_filters
            elif modified_out_filters is not None and module_i == len(module_defs) - 1:
                assert module_def["type"] in ["convolutional", "transposed_conv", "linear"], "Custom filters currently only supported for convolutions/linear!"
                if "out_features" in module_def.keys():
                    print(f"*** MODIFYING output_features from {module_def['out_features']} to {modified_out_filters} ***")
                    module_def["out_features"] = modified_out_filters
                else:
                    print(f"*** MODIFYING output_filters from {module_def['filters']} to {modified_out_filters} ***")
                    module_def["filters"] = modified_out_filters

            if prevent_global_maxpool and module_def["type"] == "global_max_pool":
                print("*** Ignoring global_max_pool as prevent_global_maxpool=True ***")
                continue

            # modify module def with latest output filters
            for k, v in module_def.items():
                if isinstance(v, types.LambdaType):
                    module_def[k] = v(output_filters[-1])

            modules, sampling_rate = mod_map[module_def["type"]](module_def, module_i, output_filters)

            if isinstance(modules, ResidualModule):
                residual.append([module_def["mode"], modules])
                
                # append residual to current modules or last residual
                if len(residual) > 1:
                    residual[-2][1].append(modules)
                else:
                    current_module_list.append(modules)
                # continue here with next module
                continue

            # Update output filters: either module has "out_filters" (custom module) or "filters" in module def
            if hasattr(modules, "out_filters"):
                output_filters.append(modules.out_filters)
            elif "filters" in module_def.keys():
                output_filters.append(int(module_def["filters"]))
            elif "out_features" in module_def.keys():
                output_filters.append(int(module_def["out_features"]))

            # Register module list and number of output filters
            if len(residual) == 0:
                current_module_list.append(modules)
            else:
                residual[-1][1].append(modules)
                
                for iel, el in enumerate(residual):
                    rs = el[0].split(":")
                    rsmode = rs[0]
                    rsnum = 1 if len(rs) < 2 else int(rs[1])
                    rsnum -= 1
                    if rsnum == 0:
                        residual[iel] = None
                        if rsmode == "cat":
                            output_filters[-1] += el[1].in_channels
                    else:
                        residual[iel][0] = ":".join([rsmode, str(rsnum)])
                residual = [el for el in residual if el is not None]
        else:
            print("*** {} layer IS NOT DEFINED ***".format(module_def["type"]))
            is_using_new_added_module_list = True
            current_module_list = new_added_module_list

    if not is_using_new_added_module_list:
        return hyperparams, module_list, sampling_rate, output_filters[-1], None
    else:
        return hyperparams, module_list, sampling_rate, output_filters[-1], new_added_module_list