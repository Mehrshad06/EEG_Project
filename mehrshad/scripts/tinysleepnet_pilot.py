import os, glob, json, random, pathlib, time
import numpy as np, pyedflib, torch
from torch import nn
from scipy.signal import welch
from sklearn.metrics import accuracy_score,f1_score,cohen_kappa_score,confusion_matrix
from torch.utils.data import DataLoader,Dataset
ROOT=pathlib.Path(__file__).resolve().parents[1]; DATA=ROOT/'data/sleepedf_pilot'; OUT=ROOT/'results/tinysleepnet_pilot'; OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(4); device='cuda' if torch.cuda.is_available() else 'cpu'
labels={'Sleep stage W':0,'Sleep stage 1':1,'Sleep stage 2':2,'Sleep stage 3':3,'Sleep stage 4':3,'Sleep stage R':4}
def load(sub):
 p=next(DATA.glob(f'SC40{sub}1*-PSG.edf')); a=next(DATA.glob(f'SC40{sub}1*-Hypnogram.edf'))
 with pyedflib.EdfReader(str(p)) as r:
  idx=r.getSignalLabels().index('EEG Fpz-Cz'); assert r.getSampleFrequency(idx)==100
  x=r.readSignal(idx).astype('float32'); start=r.getStartdatetime()
 with pyedflib.EdfReader(str(a)) as r:
  assert r.getStartdatetime()==start
  onset,duration,stage=r.readAnnotations()
 n=len(x)//3000; x=x[:n*3000].reshape(n,3000); y=np.full(n,-1,dtype=int)
 for o,d,s in zip(onset,duration,stage):
  if s in labels:
   lo=int(round(o/30));hi=int(round((o+d)/30));y[max(0,lo):min(n,hi)]=labels[s]
 sleep=np.flatnonzero((y>0)); assert len(sleep)>0
 lo=max(0,sleep[0]-60);hi=min(n,sleep[-1]+61)
 x=x[lo:hi];y=y[lo:hi];orig=np.arange(lo,hi)
 f,pow=welch(x,fs=100,window='hamming',nperseg=200,noverlap=100,axis=1)
 am=(f>=8)&(f<=12); tm=(f>=.5)&(f<=40)
 alpha=np.log10((np.trapezoid(pow[:,am],f[am],axis=1)+1e-12)/(np.trapezoid(pow[:,tm],f[tm],axis=1)+1e-12)).astype('float32')
 return x,y,alpha,orig
records={i:load(i) for i in range(6)}
# Only contiguous valid 10-epoch sequences. Test metrics cover each valid epoch once.
class Seqs(Dataset):
 def __init__(self,ids,mean,std):
  self.items=[]
  for i in ids:
   x,y,a,orig=records[i]; start=0
   while start<len(y):
    while start<len(y) and y[start]<0:start+=1
    end=start
    while end<len(y) and y[end]>=0:end+=1
    for s in range(start,end,10):
     e=min(s+10,end);self.items.append((x[s:e],y[s:e],(a[s:e]-mean)/std))
    start=end+1
 def __len__(self):return len(self.items)
 def __getitem__(self,i):
  x,y,a=self.items[i]; n=len(y); xp=np.zeros((10,3000),np.float32);yp=np.full(10,-100,np.int64);ap=np.zeros((10,1),np.float32)
  xp[:n]=x/100;yp[:n]=y;ap[:n,0]=a
  return torch.from_numpy(xp),torch.from_numpy(yp),torch.from_numpy(ap)
class Net(nn.Module):
 def __init__(self,alpha):
  super().__init__();self.alpha=alpha
  self.cnn=nn.Sequential(nn.Conv1d(1,128,50,stride=6,padding=24,bias=False),nn.BatchNorm1d(128),nn.ReLU(),nn.MaxPool1d(8,8,ceil_mode=True),nn.Dropout(.5),nn.Conv1d(128,128,8,padding='same',bias=False),nn.BatchNorm1d(128),nn.ReLU(),nn.Conv1d(128,128,8,padding='same',bias=False),nn.BatchNorm1d(128),nn.ReLU(),nn.Conv1d(128,128,8,padding='same',bias=False),nn.BatchNorm1d(128),nn.ReLU(),nn.MaxPool1d(4,4,ceil_mode=True),nn.Flatten(),nn.Dropout(.5))
  with torch.no_grad():dim=self.cnn(torch.zeros(1,1,3000)).shape[1]
  self.rnn=nn.LSTM(dim,128,batch_first=True);self.head=nn.Linear(128+int(alpha),5)
 def forward(self,x,a):
  b,t,n=x.shape;z=self.cnn(x.reshape(b*t,1,n)).reshape(b,t,-1);z,_=self.rnn(z)
  if self.alpha:z=torch.cat([z,a],-1)
  return self.head(z)
train=[0,1,2,3]; val=[4];test=[5]
a=np.concatenate([records[i][2][records[i][1]>=0] for i in train]);mean=float(a.mean());std=float(a.std());assert std>0
loaders={k:DataLoader(Seqs(ids,mean,std),batch_size=8,shuffle=(k=='train'),num_workers=0) for k,ids in [('train',train),('val',val),('test',test)]}
def ev(model,loader):
 model.eval(); yy=[];pp=[]
 with torch.no_grad():
  for x,y,a in loader:
   q=model(x.to(device),a.to(device)).argmax(-1).cpu().numpy().ravel(); y=y.numpy().ravel(); m=y>=0; yy.extend(y[m]);pp.extend(q[m])
 return dict(n=len(yy),accuracy=accuracy_score(yy,pp),macro_f1=f1_score(yy,pp,labels=list(range(5)),average='macro',zero_division=0),kappa=cohen_kappa_score(yy,pp,labels=list(range(5))),per_class_f1=f1_score(yy,pp,labels=list(range(5)),average=None,zero_division=0).tolist(),confusion=confusion_matrix(yy,pp,labels=list(range(5))).tolist())
res={}
for use in [False,True]:
 torch.manual_seed(42);np.random.seed(42);random.seed(42)
 model=Net(use).to(device); opt=torch.optim.Adam(model.parameters(),lr=.0001,weight_decay=.001); lossfn=nn.CrossEntropyLoss(weight=torch.tensor([1,1.5,1,1,1],device=device),ignore_index=-100)
 best=-1; beststate=None;history=[]
 for ep in range(1,9):
  model.train();losses=[]
  for x,y,a in loaders['train']:
   x,y,a=x.to(device),y.to(device),a.to(device);opt.zero_grad();z=model(x,a);loss=lossfn(z.reshape(-1,5),y.reshape(-1));loss.backward();nn.utils.clip_grad_value_(model.parameters(),5);opt.step();losses.append(loss.item())
  v=ev(model,loaders['val']); history.append(dict(epoch=ep,loss=float(np.mean(losses)),val_macro_f1=v['macro_f1']))
  if v['macro_f1']>best:best=v['macro_f1'];beststate={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; bestep=ep
  print('alpha',use,'epoch',ep,'val',v['macro_f1'],flush=True)
 model.load_state_dict(beststate);score=ev(model,loaders['test']);res['alpha' if use else 'baseline']=dict(best_epoch=bestep,validation_best_macro_f1=best,test=score,history=history)
 (OUT/'results.json').write_text(json.dumps(res,indent=2),encoding='utf-8')
 print('RESULT',use,score,flush=True)
meta=dict(train_subjects=train,validation_subjects=val,test_subjects=test,device=device,torch=torch.__version__,samples={str(i):len(records[i][1]) for i in records},alpha_normalization_train_mean=mean,alpha_normalization_train_std=std,notes='Pilot reimplementation, ordinary LSTM without peepholes; six subjects one night each, not original paper protocol. Stage labels only, no eye ground truth. Padding ignored in loss. 8 epochs, one seed.')
(OUT/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
