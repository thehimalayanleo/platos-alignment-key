"""Exercise the gate without downloading or running any language model."""
from model_ops import PlatonicGatedSteeringHook
import numpy as np
import torch

model=torch.nn.Module()
layer=torch.nn.Linear(2,2,bias=False)
layer.weight.data.copy_(torch.eye(2))
model.model=torch.nn.Module()
model.model.layers=torch.nn.ModuleList([layer])
x=torch.tensor([[[0.,0.],[2.,1.]],[[0.,0.],[1.,1.]]])
gate=PlatonicGatedSteeringHook(model,0,np.array([1.,0.]),np.zeros(2),1.,3.5)
with gate:
 y=layer(x)
 torch.testing.assert_close(y-x,torch.tensor([[[3.5,0.],[3.5,0.]],[[0.,0.],[0.,0.]]]))
 torch.testing.assert_close(layer(x[:,:1]),y[:,:1])
assert gate.fired_count==1 and gate.total_count==2 and gate.handle is None
torch.testing.assert_close(layer(x),x)
print('Verified threshold tie, mask reuse and hook removal')
