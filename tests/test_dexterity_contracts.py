"""Learning-boundary regression using a saved legal observation, not task success tests."""
from pathlib import Path
import sys,json
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from p2p_agent.complete import CompleteInsertion
from p2p_agent.dexterity_learning import ActorCritic,features,apply_residual,ppo_update

def test_full_skill_legal_features_and_inactive_actor():
    r=ROOT/'runs/020_aperture_differential_dev16'
    spec=json.loads((r/'public_spec.json').read_text());cal=json.loads((r/'camera_initial.json').read_text())
    d=np.load(r/'legal_ep0009_step0000.npz');packet={k:d[k] for k in d.files}
    program=CompleteInsertion(spec,cal,controller='complete_v4');base=program.act(packet)
    f=features(packet,base,spec,program)
    assert f.shape==(130,) and np.isfinite(f).all()
    np.testing.assert_array_equal(f,features(dict(packet,depth=np.full((3,3),np.nan),seed=9,object_pose=np.ones(7)),base,spec,program))
    np.testing.assert_array_equal(base,apply_residual(base,np.zeros(29),spec))
    model=ActorCritic(130);before={k:v.clone() for k,v in model.actor.state_dict().items()}
    optimizer=torch.optim.Adam(model.parameters(),lr=.0003)
    with torch.no_grad():
        dist=model.distribution(torch.tensor(f)[None]);logp=float(dist.log_prob(torch.zeros(1,29)).sum())
        value=float(model.value(torch.tensor(f)[None])[0])
    buffer=[(f,np.zeros(29,dtype=np.float32),logp,value,0.,float(i==15),0.) for i in range(16)]
    result=ppo_update(model,optimizer,buffer,0.,torch.Generator().manual_seed(3))
    assert result['actor_minibatches_with_active_actions']==0
    assert all(torch.equal(v,model.actor.state_dict()[k]) for k,v in before.items())
