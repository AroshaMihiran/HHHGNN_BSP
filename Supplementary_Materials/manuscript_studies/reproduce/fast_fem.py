"""Batched implementation of the archive's six-DOF Timoshenko beam / lashing assembly."""
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

LINK_COLS=('KUx_kN_per_m','KUy_kN_per_m','KUz_kN_per_m','KRx_kNm_per_rad','KRy_kNm_per_rad','KRz_kNm_per_rad')

def element_matrices(j,m,ends=None):
    if ends is None:
        ids=pd.Index(j.Joint_ID)
        ends=ids.get_indexer(m[['Start_Joint_ID','End_Joint_ID']].to_numpy().ravel()).reshape(-1,2)
    if np.any(ends<0):raise ValueError('Missing beam endpoint')
    coords=j[['X','Y','Z']].to_numpy(dtype=float)
    ds=coords[ends[:,1]]-coords[ends[:,0]]
    L=np.linalg.norm(ds,axis=1)
    if np.any(L<1e-12):raise ValueError('Zero-length beam')
    e1=ds/L[:,None]
    vertical=abs(e1[:,2])>.9999
    e2=np.zeros_like(e1);e2[:,2]=1.;e2[vertical]=[1.,0.,0.]
    e2-=np.einsum('ij,ij->i',e2,e1)[:,None]*e1
    e2/=np.linalg.norm(e2,axis=1)[:,None]
    rot=np.stack((e1,e2,np.cross(e1,e2)),axis=1)
    transform=np.zeros((len(m),12,12))
    for n in range(4):transform[:,3*n:3*n+3,3*n:3*n+3]=rot
    od=m.Diameter_mm.to_numpy()/1000
    inner=np.maximum(0.,od-2.*m.Thickness_mm.to_numpy()/1000)
    A=np.pi/4*(od**2-inner**2)
    I=np.pi/64*(od**4-inner**4)
    E=m.Elastic_Modulus_MPa.to_numpy()*1000
    G=E/(2.*(1.+.35))
    local=np.zeros_like(transform)
    for ai,bi,coef in [(0,6,E*A/L),(3,9,G*(2.*I)/L)]:
        local[:,ai,ai]=coef;local[:,bi,bi]=coef
        local[:,ai,bi]=-coef;local[:,bi,ai]=-coef
    phi=12.*E*I/(.5*G*A*L*L)
    f=E*I/((1.+phi)*L**3)
    for a,b,c,d,sign in [(1,5,7,11,1.),(2,4,8,10,-1.)]:
        for u,v,mult in [(a,a,1.),(c,c,1.),(a,c,-1.),(c,a,-1.)]:local[:,u,v]=12.*f*mult
        for u,v,mult in [(a,b,1.),(b,a,1.),(a,d,1.),(d,a,1.),(c,b,-1.),(b,c,-1.),(c,d,-1.),(d,c,-1.)]:
            local[:,u,v]=sign*mult*6.*f*L
        local[:,b,b]=local[:,d,d]=(4.+phi)*f*L*L
        local[:,b,d]=local[:,d,b]=(2.-phi)*f*L*L
    global_k=transform.transpose(0,2,1)@local@transform
    return rot,global_k


def assemble(j,m,k):
    ids=pd.Index(j.Joint_ID)
    ends=ids.get_indexer(m[['Start_Joint_ID','End_Joint_ID']].to_numpy().ravel()).reshape(-1,2)
    ln=ids.get_indexer(k[['Original_Joint_ID','Offset_Joint_ID']].to_numpy().ravel()).reshape(-1,2)
    if np.any(ln<0):raise ValueError('Missing lashing endpoint')
    coords=j[['X','Y','Z']].to_numpy(dtype=float)
    _,global_k=element_matrices(j,m,ends)
    dofs=(6*ends[:,:,None]+np.arange(6)).reshape(-1,12)
    elem,ii,jj=np.nonzero(global_k)
    rows=[dofs[elem,ii]];cols=[dofs[elem,jj]];vals=[global_k[elem,ii,jj]]
    v=k[list(LINK_COLS)].to_numpy(dtype=float)
    v=np.where(v<=0.,1.e10,v).ravel()
    di=(6*ln[:,0,None]+np.arange(6)).ravel()
    dj=(6*ln[:,1,None]+np.arange(6)).ravel()
    # Preserve the exact element-then-link addition order, including rigid penalty DOFs.
    rows.append(np.stack([di,dj,di,dj],axis=1).ravel());cols.append(np.stack([di,dj,dj,di],axis=1).ravel())
    vals.append(np.stack([v,v,-v,-v],axis=1).ravel())
    ndof=6*len(j)
    code=np.concatenate(rows)*ndof+np.concatenate(cols)
    unique,inv=np.unique(code,return_inverse=True)
    entries=np.zeros(len(unique))
    np.add.at(entries,inv,np.concatenate(vals))
    matrix=csc_matrix((entries,(unique//ndof,unique%ndof)),shape=(ndof,ndof))
    matrix.eliminate_zeros()
    fixed=np.zeros((len(j),6),dtype=bool)
    fixed[(abs(coords[:,2])<1.e-6) | j.Connection_Type.eq('bracing-base-offset').to_numpy(),:3]=True
    putlog=j.has_putlog.fillna(0).to_numpy()==1
    for c,default,slot in [('restrain_U1',0,0),('restrain_U2',1,1),('restrain_U3',0,2)]:
        fixed[:,slot]|=putlog & (j[c].fillna(default).to_numpy()!=0)
    return matrix,~fixed.ravel()


class LinearSystem:
    def __init__(self,j,m,k):
        self.K,self.free=assemble(j,m,k)
        self.factor=splu(self.K[self.free][:,self.free].tocsc())

    def response(self,j):
        free=self.free
        loads=np.zeros(len(j)*6)
        loads[2::6]=-j[['self_weight_kN','impact_load_kN','working_load_kN']].fillna(0).sum(axis=1).to_numpy()
        u=np.zeros(len(loads));u[free]=self.factor.solve(loads[free])
        residual=self.K@u-loads
        relative=np.max(abs(residual[free]))/max(1.,np.max(abs(loads)))
        if relative>1.e-4 or not np.isfinite(relative):raise ValueError(f'FEM free residual {relative:g}')
        residual[free]=0.
        return u.reshape(-1,6),residual.reshape(-1,6)


def solve(j,m,k):
    return LinearSystem(j,m,k).response(j)

