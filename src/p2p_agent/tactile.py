"""Adapted dc77a6b7 FingerTactileEncoder: per-finger masks and bounded history.

Only force, encoder FK and timestamps; independent learned copy in each RL.
"""
import torch
from torch import nn

class FingerTactileEncoder(nn.Module):
    def __init__(self,hidden=64,contact_threshold_N=.1):
        super().__init__();self.threshold=contact_threshold_N
        self.finger_id=nn.Embedding(5,8)
        self.spatial=nn.Sequential(nn.Linear(35,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,32),nn.SiLU())
        self.per_finger=nn.GRUCell(32,32)
        self.fusion=nn.Sequential(nn.Linear(160,128),nn.SiLU(),nn.Linear(128,hidden),nn.LayerNorm(hidden))
    def forward(self,tactile,valid):
        if set(tactile)!={'force_w_N','force_local_N','position_base_m','rotation_base','time_s'}:raise ValueError('Non-whitelisted tactile field')
        force=tactile['force_w_N'];b,t,f,c=force.shape
        if (f,c)!=(5,3) or valid.shape!=(b,t,5):raise ValueError('Expected B,T,5,3 force, B,T,5 mask')
        local=tactile['force_local_N'];pos=tactile['position_base_m'];rot=tactile['rotation_base']
        valid=valid.bool();pair=valid&torch.roll(valid,1,1);pair[:,0]=False
        dt=tactile['time_s']-torch.roll(tactile['time_s'],1,1)
        if ((dt[:,:,None]<=0)&pair).any():raise ValueError('Non-increasing tactile times')
        dt=torch.where(dt>0,dt,torch.ones_like(dt)).to(force.dtype)
        velocity=torch.where(pair[:,:,:,None],(pos-torch.roll(pos,1,1))/dt[:,:,None,None],0.).clamp(-5,5)
        delta=torch.where(pair[:,:,:,None],local-torch.roll(local,1,1),0.)
        norm=force.norm(dim=-1,keepdim=True);contact=norm>self.threshold;previous=torch.roll(contact,1,1)
        onset=contact&~previous&pair[:,:,:,None];release=~contact&previous&pair[:,:,:,None]
        signed_log=lambda x: torch.where(x>=0,torch.log1p(x.clamp(0,100)), -torch.log1p((-x).clamp(0,100)))
        identity=self.finger_id(torch.arange(5,device=force.device))[None,None].expand(b,t,-1,-1)
        features=torch.cat([signed_log(force),signed_log(local),pos,rot[...,:,:2].transpose(-1,-2).flatten(-2),velocity,signed_log(delta),torch.log1p(norm.clamp_max(100)),contact.float(),onset.float(),release.float(),dt[:,:,None,None].expand(b,t,5,1),pair[:,:,:,None].float(),identity],-1)
        features=self.spatial(torch.where(valid[:,:,:,None],features,0.))
        hidden=force.new_zeros(b*5,32)
        if bool(valid.all()):
            # Same GRUCell parameters and equations; fused sequence kernel avoids
            # 24 Python dispatches. Missing-sample masks retain the exact old path.
            sequence=features.permute(1,0,2,3).reshape(t,b*5,32).contiguous()
            weights=[self.per_finger.weight_ih,self.per_finger.weight_hh,self.per_finger.bias_ih,self.per_finger.bias_hh]
            _,last=torch._VF.gru(sequence,hidden[None],weights,True,1,0.,self.training,False,False)
            hidden=last[0]
        else:
            for i in range(t):hidden=torch.where(valid[:,i].reshape(-1,1),self.per_finger(features[:,i].reshape(-1,32),hidden),hidden)
        result=self.fusion(hidden.reshape(b,160));return torch.where(valid.any((1,2))[:,None],result,0.)
