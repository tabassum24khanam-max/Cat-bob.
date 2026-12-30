# puts three day brains (LightGBM text) into a copy of the live model file, the night part stays. usage: exp.py PREFIX OUT.npz OLD.npz
import numpy as np,re,sys
def trees(path):
    for b in open(path).read().split('\nTree=')[1:]:
        g=lambda k:(re.search(rf'^{k}=(.*)$',b,re.M).group(1)).split(); assert int(g('num_cat')[0])==0
        yield np.array(g('split_feature'),np.int16),np.array(g('threshold'),np.float64),np.array(g('decision_type'),np.int8),np.array(g('left_child'),np.int32),np.array(g('right_child'),np.int32),np.array(g('leaf_value'),np.float64)
out=dict(np.load(sys.argv[3])); F,T,D,L,R,V,root=[],[],[],[],[],[],[]; n=v=k=0
for s in(7,8,9):
    for f,t,d,l,r,val in trees(f'{sys.argv[1]}.{s}.txt'):
        fix=lambda c: np.where(c>=0,c+n,c-v); root.append(n); F.append(f); T.append(t); D.append(d); L.append(fix(l)); R.append(fix(r)); V.append(val); n+=len(f); v+=len(val); k+=1
c=np.concatenate; assert set(c(D).tolist())<={2,8,10,0},set(c(D).tolist())
old={x:y.shape for x,y in out.items() if x.startswith('day_')}
out.update(day_root=np.array(root,np.int32),day_fact=c(F),day_cut=c(T),day_kind=c(D),day_left=c(L).astype(np.int32),day_right=c(R).astype(np.int32),day_value=(c(V)/3).astype(np.float64)); print(k,'trees',n,'questions; old',old,'new',{x:y.shape for x,y in out.items() if x.startswith('day_')}); np.savez_compressed(sys.argv[2],**out)
