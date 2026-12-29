"""Parameter-preserving deterministic mirror padding for Conv1d and Conv2d."""
import torch
from torch import nn

def mirror(x, axis, p):
    if not p:
        return x
    return torch.cat((x.narrow(axis,1,p).flip([axis]), x,
                      x.narrow(axis,x.size(axis)-p-1,p).flip([axis])),dim=axis)

def replace_padding(model):
    for layer in model.modules():
        if isinstance(layer,(nn.Conv1d,nn.Conv2d)) and layer.padding_mode=='reflect':
            pads=layer.padding
            layer.padding_mode='zeros'
            layer.padding=(0,)*len(pads)
            def pre(module,args,pads=pads):
                x=args[0]
                for axis,p in enumerate(reversed(pads),1):
                    x=mirror(x,-axis,p)
                return (x,)
            layer.register_forward_pre_hook(pre)
