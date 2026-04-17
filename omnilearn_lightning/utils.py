import os
import re

import torch.nn as nn


def get_param_groups(model, wd, lr):
    no_decay, decay = [], []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if any(keyword in name for keyword in model.no_weight_decay()):
            no_decay.append(param)
        else:
            decay.append(param)

    param_groups = [
        {"params": decay, "weight_decay": wd, "lr": lr},
        {"params": no_decay, "weight_decay": 0.0, "lr": lr},
    ]

    return param_groups


def get_version_number(out_dir_save_tag):
    version = 0
    for name in (
        os.listdir(out_dir_save_tag) if os.path.exists(out_dir_save_tag) else []
    ):
        if os.path.isdir(os.path.join(out_dir_save_tag, name)) and name.startswith("v"):
            try:
                ver_num = int(name.split("_")[0][1:])
                if ver_num >= version:
                    version = ver_num + 1
            except ValueError:
                pass

    return version


def is_master_node():
    if "RANK" in os.environ:
        return int(os.environ["RANK"]) == 0
    else:
        return True
