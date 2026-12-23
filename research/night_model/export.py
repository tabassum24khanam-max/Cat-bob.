import os
# LightGBM text models -> plain numbers for numpy. usage: export.py out.npz
import numpy as np,sys,re
S=os.environ.get('LAB','lab/')
def trees(path):
    for b in open(path).read().split('\nTree=')[1:]:
        g=lambda k:(re.search(rf'^{k}=(.*)$',b,re.M).group(1)).split(); assert int(g('num_cat')[0])==0
        yield np.array(g('split_feature'),np.int16),np.array(g('threshold'),np.float64),np.array(g('decision_type'),np.int8),np.array(g('left_child'),np.int32),np.array(g('right_child'),np.int32),np.array(g('leaf_value'),np.float64)
out={}
for name in('night','day'):
    F,T,D,L,R,V,root=[],[],[],[],[],[],[]; n=v=0; k=0
    for s in(7,8,9):
        for f,t,d,l,r,val in trees(f'{S}nb/{name}.{s}.txt'):
            fix=lambda c: np.where(c>=0,c+n,c-v)            # inside: number of the next question. below zero: -(1+number of the answer)
            root.append(n); F.append(f); T.append(t); D.append(d); L.append(fix(l)); R.append(fix(r)); V.append(val); n+=len(f); v+=len(val); k+=1
    c=np.concatenate; assert set(c(D).tolist())<={2,8,10,0},set(c(D).tolist())
    out.update({name+'_root':np.array(root,np.int32),name+'_fact':c(F),name+'_cut':c(T),name+'_kind':c(D),name+'_left':c(L).astype(np.int32),name+'_right':c(R).astype(np.int32),name+'_value':(c(V)/3).astype(np.float64)}); print(name,k,'trees',n,'questions',v,'answers','kinds',{int(a):int((c(D)==a).sum()) for a in set(c(D).tolist())})
np.savez_compressed(sys.argv[1],**out)
