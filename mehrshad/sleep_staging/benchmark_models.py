"""Controlled architecture adaptations; NOT paper-protocol reproductions."""
import math,sys,importlib.util
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence
from pathlib import Path
import sleep_pipeline as p
class SameConv(nn.Conv1d):
 def forward(self,x):
  total=max(0,(math.ceil(x.shape[-1]/self.stride[0])-1)*self.stride[0]+self.kernel_size[0]-x.shape[-1])
  return super().forward(F.pad(x,(total//2,total-total//2)))
def block(i,o,k,s=1):return [SameConv(i,o,k,stride=s,bias=False),nn.BatchNorm1d(o),nn.ReLU()]
class Branch(nn.Module):
 def __init__(self,large=False,tiny=False):
  super().__init__();w=128 if tiny else 64;first=400 if large else 50;stride=50 if large else 6;pool=4 if large else 8
  layers=block(1,w,first,stride)+[nn.MaxPool1d(pool,ceil_mode=True),nn.Dropout(.5)]
  for _ in range(3):layers+=block(w,128,6 if large else 8);w=128
  layers += [nn.MaxPool1d(2 if large else 4,ceil_mode=True),nn.Flatten(),nn.Dropout(.5)]
  self.net=nn.Sequential(*layers)
 def forward(self,x):return self.net(x)
class Peephole(nn.Module):
 def __init__(self,n,h=128):
  super().__init__();self.h=h;self.gates=nn.Linear(n+h,h*4);self.pi=nn.Parameter(torch.zeros(h));self.pf=nn.Parameter(torch.zeros(h));self.po=nn.Parameter(torch.zeros(h))
 def forward(self,x):
  h=x.new_zeros(x.shape[0],self.h);c=h.clone();out=[]
  for z in x.unbind(1):
   i,j,f,o=self.gates(torch.cat([z,h],-1)).chunk(4,-1)
   c=torch.sigmoid(f+1+self.pf*c)*c+torch.sigmoid(i+self.pi*c)*torch.tanh(j)
   h=torch.sigmoid(o+self.po*c)*torch.tanh(c);out.append(h)
  return torch.stack(out,1)
def packed(rnn,z,lengths):
 a=pack_padded_sequence(z,lengths.cpu(),batch_first=True,enforce_sorted=False);a,_=rnn(a);return pad_packed_sequence(a,batch_first=True,total_length=z.shape[1])[0]
class Architecture(nn.Module):
 def __init__(self,kind,alpha):
  super().__init__();self.kind=kind;self.alpha=alpha
  if kind=='ours':
   p.CFG.update(alpha=alpha,norm='group');self.own=p.SleepNet();return
  if kind=='iit_adapted':
   path=Path(__file__).parent/'vendor/iitnet_resnet.py';spec=importlib.util.spec_from_file_location('iit_resnet',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
   self.feature=mod.ResNetFeature(dict(num_layers=50,seq_len=1,dropout_rate=.5))
   self.rnn=nn.LSTM(128,128,num_layers=2,bidirectional=True,batch_first=True);dim=256
  elif kind=='spectral_gru':
   self.frame=nn.GRU(80,64,bidirectional=True,batch_first=True);self.att=nn.Linear(128,1);self.rnn=nn.GRU(128,128,bidirectional=True,batch_first=True);dim=256
   self.register_buffer('window',torch.hann_window(200))
  else:
   self.small=Branch(tiny=kind=='tiny_code')
   # Shape probe in eval mode must not modify BatchNorm running statistics.
   self.small.eval()
   with torch.no_grad():n=self.small(torch.zeros(1,1,3000)).shape[-1]
   self.small.train()
   if kind in ['deep_adapted','seq2seq_adapted']:
    self.large=Branch(large=True);self.large.eval()
    with torch.no_grad():n+=self.large(torch.zeros(1,1,3000)).shape[-1]
    self.large.train()
   if kind=='tiny_code':self.rnn=Peephole(n);dim=128
   elif kind=='deep_adapted':
    self.rnn=nn.LSTM(n,512,num_layers=2,bidirectional=True,batch_first=True,dropout=.5);self.residual=nn.Linear(n,1024);dim=1024
   elif kind=='seq2seq_adapted':
    self.rnn=nn.LSTM(n,128,num_layers=2,bidirectional=True,batch_first=True,dropout=.5)
    self.embed=nn.Embedding(6,32);self.decoder=nn.LSTMCell(32+256,256);dim=256
   else:raise ValueError(kind)
  self.drop=nn.Dropout(.5);self.head=nn.Linear(dim+3*int(alpha),5)
 def forward(self,x,a,teacher=None):
  if self.kind=='ours':return self.own(x,a)
  b,t,n=x.shape;lengths=(x.abs().sum(-1)>0).sum(-1).clamp(min=1)
  if self.kind=='iit_adapted':
   z=self.feature(x.reshape(b*t,1,n));s=z.shape[1];z=z.reshape(b,t*s,128);z=packed(self.rnn,z,lengths*s).reshape(b,t,s,256)
   z=torch.cat([z[:,:,-1,:128],z[:,:,0,128:]],-1)
  elif self.kind=='spectral_gru':
   with torch.autocast(device_type=x.device.type,enabled=False):
    st=torch.stft(x.reshape(b*t,n).float(),n_fft=200,hop_length=100,win_length=200,window=self.window,return_complex=True)
    z=torch.log1p(st[:,1:81].abs().square()).transpose(1,2)
   z,_=self.frame(z);w=self.att(z).softmax(1);z=(z*w).sum(1).reshape(b,t,128);z=packed(self.rnn,z,lengths)
  else:
   z=self.small(x.reshape(b*t,1,n))
   if hasattr(self,'large'):z=torch.cat([z,self.large(x.reshape(b*t,1,n))],-1)
   z=z.reshape(b,t,-1)
   if self.kind=='tiny_code':z=self.rnn(z)
   elif self.kind=='deep_adapted':z=packed(self.rnn,z,lengths)+self.residual(z)
   else:
    packed_input=pack_padded_sequence(z,lengths.cpu(),batch_first=True,enforce_sorted=False)
    packed_memory,(eh,ec)=self.rnn(packed_input)
    memory=pad_packed_sequence(packed_memory,batch_first=True,total_length=t)[0];mask=torch.arange(t,device=x.device)[None,:]<lengths[:,None]
    h=torch.cat([eh[-2],eh[-1]],-1);c=torch.cat([ec[-2],ec[-1]],-1);token=torch.full((b,),5,device=x.device,dtype=torch.long);outs=[]
    for _ in range(t):
     scores=torch.bmm(memory,h.unsqueeze(-1)).squeeze(-1).masked_fill(~mask,-1e4);context=torch.bmm(scores.softmax(-1).unsqueeze(1),memory).squeeze(1)
     h,c=self.decoder(torch.cat([self.embed(token),context],-1),(h,c));outs.append(h)
     if self.training and teacher is not None:token=teacher[:,len(outs)-1].clamp(min=0)
     else:token=self.head(torch.cat([h,a[:,len(outs)-1]],-1) if self.alpha else h).argmax(-1).detach()
    z=torch.stack(outs,1)
  if self.alpha:z=torch.cat([z,a],-1)
  return self.head(self.drop(z))
CARDS={
 'tiny_code':'TF-SAME CNN128+peephole LSTM128 from official TinySleepNet topology. Common z-score, 10-epoch chunks, reduced-budget AdamW; no signal/sequence augmentation or state carry. Not original training reproduction. Code stride6 vs figure Fs/4 discrepancy retained from released code.',
 'deep_adapted':'Dual-resolution CNN64/128 + 2-layer BiLSTM512 + residual1024; no original oversampled pretraining, peepholes, or original state-carry. PyTorch architectural adaptation, NOT official DeepSleepNet result.',
 'iit_adapted':'Official ResNet50 feature extractor reused unmodified (MIT); 2-layer subepoch BiLSTM128. Per-epoch outputs within chunks replace official sliding-window last-target classifier. Offline future context; NOT original IITNet evaluation.',
 'seq2seq_adapted':'Dual CNN + 2-layer bidirectional encoder + attention autoregressive decoder using own prior predictions. FULL v2: train-only teacher forcing and encoder-state initialization; validation/test autoregressive. Screening v1 used no teacher forcing/zero init. No beam search, different decoder size/loss; NOT original SleepEEGNet reproduction.',
 'spectral_gru':'Log spectrogram + frame BiGRU attention + epoch BiGRU inspired by hierarchical SeqSleepNet. NO learned filterbank or MASS pretraining; NOT SeqSleepNet+ (FT).',
 'ours':'Current compact CNN64 + GroupNorm + LSTM128, with/without explicit alpha. Same common protocol as other adaptations.'}
