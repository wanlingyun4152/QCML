"""Keep all original input embeddings; append new molecular-category embeddings."""
import hashlib
import numpy as np
import torch
from torch import nn
from .io import require


class FeatureTransformer(nn.Module):
    def __init__(self,input_dim,output_dim,d_model=64,heads=2,layers=2,ff_dim=256,dropout=.1):
        super().__init__();require(input_dim in (14,16),'Expected original14 or extended16 input')
        self.input_dim=input_dim;self.added_features=input_dim-14
        self.feature_weight=nn.Parameter(torch.empty(14,d_model))
        self.feature_bias=nn.Parameter(torch.empty(14,d_model))
        if self.added_features:
            self.added_feature_weight=nn.Parameter(torch.empty(self.added_features,d_model))
            self.added_feature_bias=nn.Parameter(torch.empty(self.added_features,d_model))
        self.readout=nn.Parameter(torch.empty(1,1,d_model))
        self.layers=nn.ModuleList([nn.TransformerEncoderLayer(d_model=d_model,nhead=heads,
            dim_feedforward=ff_dim,dropout=dropout,activation='gelu',batch_first=True,norm_first=True)
            for _ in range(layers)])
        self.final_norm=nn.LayerNorm(d_model);self.head=nn.Linear(d_model,output_dim)
        for name in ['feature_weight','feature_bias','readout']:
            nn.init.normal_(getattr(self,name),std=.02)
        if self.added_features:
            nn.init.normal_(self.added_feature_weight,std=.02);nn.init.normal_(self.added_feature_bias,std=.02)
        nn.init.normal_(self.head.weight,std=.02);nn.init.zeros_(self.head.bias)

    def tokens(self,x):
        require(x.ndim==2 and x.shape[1]==self.input_dim,'Input dimension mismatch')
        h=x[:,:14].unsqueeze(-1)*self.feature_weight.unsqueeze(0)+self.feature_bias.unsqueeze(0)
        if self.added_features:
            added=x[:,14:].unsqueeze(-1)*self.added_feature_weight.unsqueeze(0)+self.added_feature_bias.unsqueeze(0)
            h=torch.cat([h,added],dim=1)
        return torch.cat([self.readout.expand(x.shape[0],-1,-1),h],dim=1)

    def encode(self,x):
        h=self.tokens(x);mask=None
        if self.added_features:
            # Inactive appended category tokens cannot perturb the old representation.
            # All fourteen old tokens, including zero-valued original categories, remain.
            mask=torch.cat([torch.zeros((len(x),15),dtype=torch.bool,device=x.device),x[:,14:]==0],dim=1)
        for layer in self.layers:
            h=layer(h) if mask is None else layer(h,src_key_padding_mask=mask)
        return self.final_norm(h[:,0,:])

    def forward(self,x):return self.head(self.encode(x))


def is_backbone(name):
    return name in ('readout','feature_weight','feature_bias') or name.startswith(('layers.','final_norm.'))


def tensor_hash(state,names):
    h=hashlib.sha256()
    for name in sorted(names):
        a=state[name].detach().cpu().contiguous().numpy()
        h.update(name.encode());h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
    return h.hexdigest()


def initialize_target(source_state,architecture,output_dim,train_y,seed,input_dim=14):
    source=FeatureTransformer(14,303,**architecture);source.load_state_dict(source_state,strict=True)
    torch.manual_seed(230000+int(seed));target=FeatureTransformer(input_dim,output_dim,**architecture)
    with torch.no_grad():
        nn.init.normal_(target.head.weight,std=.001)
        target.head.bias.copy_(torch.as_tensor(np.mean(train_y,axis=0),dtype=torch.float32))
    state=target.state_dict();copied=[k for k in state if is_backbone(k)]
    random_before=tensor_hash(state,copied)
    for name in copied:
        require(name in source_state and source_state[name].shape==state[name].shape,'Source tensor mismatch: '+name)
        state[name]=source_state[name].detach().clone()
    target.load_state_dict(state,strict=True);actual=target.state_dict()
    require(all(torch.equal(actual[k],source_state[k]) for k in copied),'Source transfer was not exact')
    require(all(torch.equal(actual[k],source_state[k]) for k in ['feature_weight','feature_bias']),
            'Original input embeddings were replaced')
    audit={'source_joint_tasks':17,'source_input_dim':14,'target_input_dim':input_dim,'new_input_dim':input_dim,
        'new_output_dim':output_dim,'copied_tensor_names':copied,'copied_tensor_count':len(copied),
        'copied_parameter_count':sum(actual[k].numel() for k in copied),
        'original_input_embeddings_copied_exactly':True,'original_input_embedding_parameters':1792,
        'source_backbone_tensor_sha256':tensor_hash(source_state,copied),
        'target_initial_backbone_tensor_sha256':tensor_hash(actual,copied),
        'random_backbone_before_transfer_sha256':random_before,'exact_backbone_copy_passed':True,
        'norm_first':True,'new_parameters':[k for k in actual if not is_backbone(k)],
        'added_category_order':['N2','H6'] if input_dim==16 else [],
        'inactive_added_categories_masked':input_dim==16,'head_bias_initialization':'target_train_label_mean_only',
        'optimizer_state_transferred':False,'all_target_layers_finetuned_after_warmup':True,
        'original_input_embeddings_frozen_during_head_warmup':True}
    require(random_before!=audit['source_backbone_tensor_sha256'],'Source transfer equals random initialization')
    return target,audit


def set_stage(model,warmup):
    for name,p in model.named_parameters():p.requires_grad_(not warmup or not is_backbone(name))
    model.train()
    if warmup:model.layers.eval();model.final_norm.eval()


def predict(model,x,batch_size=64):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.as_tensor(x[i:i+batch_size],dtype=torch.float32)).cpu().numpy()
                               for i in range(0,len(x),batch_size)],axis=0)


def batch_check(model,x):
    a=predict(model,x);b=predict(model,x,batch_size=1)
    require(np.allclose(a,b,rtol=1e-5,atol=1e-5),'Batch-dependent predictions')
    return {'passed':True,'max_abs_difference':float(np.max(abs(a-b))),'rtol':1e-5,'atol':1e-5}
