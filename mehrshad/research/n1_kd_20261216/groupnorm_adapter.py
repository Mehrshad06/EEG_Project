"""Prespecified validation-stage normalization ablation; not paper replication."""
import sys,json
import torch
from torch import nn
import kd_pipeline as p
import train_corrected_kd as runner
OriginalModel=p.Model
def replace_bn(module):
    for name,child in list(module.named_children()):
        if isinstance(child,(nn.BatchNorm1d,nn.BatchNorm2d)):
            groups=min(8,child.num_features)
            while child.num_features%groups:groups-=1
            norm=nn.GroupNorm(groups,child.num_features,eps=child.eps)
            with torch.no_grad():norm.weight.copy_(child.weight);norm.bias.copy_(child.bias)
            setattr(module,name,norm)
        else:replace_bn(child)
class GroupNormModel(OriginalModel):
    def __init__(self,role):super().__init__(role);replace_bn(self)
if __name__=='__main__':
    assert '--run' in sys.argv,'Use a separate named run, never overwrite BatchNorm results'
    name=sys.argv[sys.argv.index('--run')+1];assert 'gn' in name.lower()
    path=p.WORK/'runs'/name/'normalization.json';info=dict(type='GroupNorm',groups=8,source_sha256=p.digest(p.WORK/'groupnorm_adapter.py'),purpose='Validation-only architecture stability ablation before any corrected-pilot test evaluation',starting_weights='same seeded conv/linear/recurrent initialization as BatchNorm; no old checkpoint imported')
    if path.exists():assert json.loads(path.read_text())==info
    else:p.save(path,info)
    p.Model=GroupNormModel;runner.main()
