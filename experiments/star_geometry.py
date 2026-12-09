"""Position-constrained sparse star mapping and held-out PnP localization."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import itertools,json
from pathlib import Path
import cv2,numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
def initial_rotation(rows,xyz):
    a=np.array([xyz[r['i']]-xyz[r['j']] for r in rows]);a/=np.linalg.norm(a,axis=1,keepdims=True)
    b=np.array([r['t'] for r in rows]);w=np.array([r['inliers'] for r in rows])
    best=-1;Rbest=None
    for i,j in itertools.combinations(range(len(rows)),2):
        if abs(a[i]@a[j])>.98:continue
        for si,sj in itertools.product((-1,1),repeat=2):
            R,_=Rotation.align_vectors(b[[i,j]]*np.array([si,sj])[:,None],a[[i,j]])
            r=R.as_matrix();ang=np.arccos(np.clip(abs((a@r.T*b).sum(1)),0,1))
            score=np.sum(w*np.maximum(0,1-ang/np.radians(5)))
            if score>best:best=score;Rbest=r
    for _ in range(3):
        ang=np.arccos(np.clip(abs((a@Rbest.T*b).sum(1)),0,1));inside=ang<np.radians(5)
        signs=np.sign((a@Rbest.T*b).sum(1));R,_=Rotation.align_vectors(b[inside]*signs[inside,None],a[inside],weights=w[inside])
        Rbest=R.as_matrix()
    return Rbest,np.degrees(np.arccos(np.clip(abs((a@Rbest.T*b).sum(1)),0,1)))

HERE=Path(__file__).resolve().parent


def emit(stage,**kwargs):print(json.dumps(dict(stage=stage,**kwargs)),flush=True)

def appearance_pairs(ds):
    pairs={}
    for i,j in itertools.combinations(range(13),2):
        dd=cdist(ds[f'd{i}'],ds[f'd{j}']);cc=cdist(ds[f'c{i}'],ds[f'c{j}'])
        mm=np.abs(ds[f'm{i}'][:,None]-ds[f'm{j}'][None,:])
        cost=dd+cc*.7+np.minimum(mm,3)*.06
        order=np.argsort(cost,axis=1)[:,:2];reverse=np.argmin(cost,axis=0)
        aa=np.arange(len(cost));bb=order[:,0]
        use=(reverse[bb]==aa)&(cost[aa,bb]<.9*cost[aa,order[:,1]])&(cc[aa,bb]<.18)&(mm[aa,bb]<1.5)
        pairs[f'{i}_{j}']=np.c_[aa[use],bb[use],cost[aa[use],bb[use]]]
    return pairs

def pair_data(pairs,i,j):
    if i<j:return pairs[f'{i}_{j}']
    return pairs[f'{j}_{i}'][:,[1,0,2]]

def rays(points,R,focal):
    a=np.c_[(points-[640,400])/focal,np.ones(len(points))]@R.T
    return a/np.linalg.norm(a,axis=1,keepdims=True)

def pair_direction(a,b,focal):
    cross=np.cross(a,b);norm=np.linalg.norm(cross,axis=1)
    use=(norm>np.sin(np.radians(.15)))&(norm<np.sin(np.radians(15)))
    cross=cross[use];cross/=np.linalg.norm(cross,axis=1,keepdims=True)
    if len(cross)<5:return None
    ii,jj=np.triu_indices(len(cross),1)
    candidates=np.cross(cross[ii],cross[jj]);n=np.linalg.norm(candidates,axis=1)
    candidates=candidates[n>1e-5]/n[n>1e-5,None]
    if len(candidates)>3000:
        rng=np.random.default_rng(725);candidates=candidates[rng.choice(len(candidates),3000,False)]
    score=np.sum(abs(candidates@cross.T)<np.sin(2/focal),axis=1)
    t=candidates[np.argmax(score)]
    for _ in range(2):
        inside=abs(cross@t)<np.sin(2/focal)
        _,_,vt=np.linalg.svd(cross[inside],full_matrices=False);t=vt[-1]
    return dict(t=t.tolist(),inliers=int(inside.sum()))

def project_points(points,centers,rotations,focals):
    cam=np.einsum('ni,nij->nj',points-centers,rotations)
    z=cam[:,2]
    safe=np.where(abs(z)>.01,z,np.where(z>=0,.01,-.01))
    return cam[:,:2]/safe[:,None]*focals[:,None]+[640,400],z

def triangulate(centers,rr):
    A=np.eye(3)[None,:,:]-rr[:,:,None]*rr[:,None,:]
    return np.linalg.lstsq(A.sum(0),np.einsum('nij,nj->ni',A,centers).sum(0),rcond=None)[0]

def build_tracks(ds,pairs,train,systems,C,rr,cal,Q):
    edges=[]
    for i,j in itertools.combinations(train,2):
        if systems[i]==systems[j]:continue
        pairsij=pair_data(pairs,i,j);ai=pairsij[:,0].astype(int);bj=pairsij[:,1].astype(int)
        a,b=rr[i][ai],rr[j][bj];t=C[j]-C[i]
        n=np.cross(a,b)
        denom=np.maximum(np.linalg.norm(np.cross(a,t),axis=1),1e-9)
        error=abs(n@t)/denom*cal['focals'][j]
        parallax=np.degrees(np.arccos(np.clip((a*b).sum(1),-1,1)))
        good=np.where((error<2)&(parallax>.15)&(parallax<15))[0]
        for k in good:edges.append((float(pairsij[k,2]+error[k]*.05),(i,int(ai[k])),(j,int(bj[k]))))
    # Conservative union: a track may never contain two detections from one image.
    parent={};members={}
    def root(a):
        if a not in parent:parent[a]=a;members[a]={a[0]:a[1]}
        while parent[a]!=a:
            parent[a]=parent[parent[a]];a=parent[a]
        return a
    for _,a,b in sorted(edges):
        ra,rb=root(a),root(b)
        if ra==rb or set(members[ra])&set(members[rb]):continue
        if len(members[ra])<len(members[rb]):ra,rb=rb,ra
        parent[rb]=ra;members[ra].update(members.pop(rb))
    tracks=[];points=[]
    for track in members.values():
        if len({systems[i] for i in track})<3:continue
        obs=sorted(track.items());vi=np.array([a for a,b in obs]);ki=np.array([b for a,b in obs])
        ray=np.array([rr[a][b] for a,b in obs]);cent=np.array([C[i] for i in vi])
        p=triangulate(cent,ray)
        pix=np.array([ds[f'p{a}'][b] for a,b in obs])
        ro=cal['rotations'][vi];fo=cal['focals'][vi]
        pred,z=project_points(np.tile(p,(len(obs),1)),cent,ro,fo)
        error=np.linalg.norm(pred-pix,axis=1)
        good=(error<3)&(z>0)
        obs=[o for o,g in zip(obs,good) if g]
        if len({systems[i] for i,k in obs})<3:continue
        p=triangulate(np.array([C[i] for i,k in obs]),np.array([rr[i][k] for i,k in obs]))
        vv=np.array([i for i,k in obs]);uv=np.array([ds[f'p{i}'][k] for i,k in obs])
        pred,z=project_points(np.tile(p,(len(obs),1)),np.array([C[i] for i in vv]),cal['rotations'][vv],cal['focals'][vv])
        if np.median(np.linalg.norm(pred-uv,axis=1))>1.5 or (z<=0).any():continue
        points.append(p);tracks.append(obs)
    return np.array(points),tracks,len(edges)

def bundle_adjust(points,tracks,ds,train,C,cal,max_nfev=65):
    # Training spacecraft centers fixed. Shared orientation, relative attitude
    # corrections, shared focal scale, and finite star positions are fitted.
    local={i:k for k,i in enumerate(train)};nc=len(train);ns=len(points)
    obs=[(s,local[i],i,k) for s,track in enumerate(tracks) for i,k in track]
    si=np.array([o[0] for o in obs]);ci=np.array([o[1] for o in obs]);ids=np.array([o[2] for o in obs])
    uv=np.array([ds[f'p{i}'][k] for s,c,i,k in obs]);cent=np.array([C[i] for i in ids])
    R0=cal['rotations'][train];f0=cal['focals'][train]
    offset=3+3*(nc-1)+1
    x0=np.r_[np.zeros(offset),points.ravel()]
    def unpack(x):
        G=Rotation.from_rotvec(x[:3]).as_matrix()
        dd=np.r_[np.zeros((1,3)),x[3:offset-1].reshape(nc-1,3)]
        R=G[None,:,:]@R0@Rotation.from_rotvec(dd).as_matrix()
        f=f0*np.exp(x[offset-1]);p=x[offset:].reshape(ns,3)
        return R,f,p,G,dd
    def residual(x):
        R,f,p,G,dd=unpack(x)
        projected,z=project_points(p[si],cent,R[ci],f[ci])
        return np.r_[(projected-uv).ravel(),dd[1:].ravel()/np.radians(.1),x[offset-1]/.3]
    sp=lil_matrix((2*len(obs)+3*(nc-1)+1,len(x0)),dtype=int)
    for n,(s,c,i,k) in enumerate(obs):
        sp[2*n:2*n+2,:3]=1;sp[2*n:2*n+2,offset-1]=1
        if c:sp[2*n:2*n+2,3+3*(c-1):3+3*c]=1
        sp[2*n:2*n+2,offset+3*s:offset+3*s+3]=1
    sp[2*len(obs):2*len(obs)+3*(nc-1),3:offset-1]=np.eye(3*(nc-1))
    sp[-1,offset-1]=1
    lo=np.full(len(x0),-np.inf);hi=-lo
    lo[:3]=-.4;hi[:3]=.4
    lo[3:offset-1]=-np.radians(2);hi[3:offset-1]=np.radians(2)
    lo[offset-1]=-.5;hi[offset-1]=.5
    fit=least_squares(residual,x0,jac_sparsity=sp.tocsr(),bounds=(lo,hi),x_scale='jac',
        loss='soft_l1',f_scale=1.,max_nfev=max_nfev,ftol=1e-6)
    R,f,p,G,dd=unpack(fit.x)
    pred,z=project_points(p[si],cent,R[ci],f[ci]);err=np.linalg.norm(pred-uv,axis=1)
    updated=[[] for _ in tracks]
    for row,e,depth in zip(obs,err,z):
        s,c,i,k=row
        if e<2.5 and depth>0:updated[s].append((i,k))
    stats=dict(observations=len(obs),median_reprojection_px=float(np.median(err)),p90_reprojection_px=float(np.percentile(err,90)),
        focal_scale=float(np.exp(fit.x[offset-1])),global_correction_deg=float(np.degrees(np.linalg.norm(fit.x[:3]))),
        evaluations=fit.nfev,converged=bool(fit.success),relative_attitude_max_deg=float(np.degrees(np.linalg.norm(dd,axis=1)).max()))
    return p,updated,G,np.exp(fit.x[offset-1]),stats,R,f

def fit_map(ds,pairs,train,positions,systems,cal,folder):
    assert len(train)==len(positions)
    known={i:positions[k] for k,i in enumerate(train)}
    rr={i:rays(ds[f'p{i}'],cal['rotations'][i],cal['focals'][i]) for i in train}
    # Direction estimation and absolute orientation use training views only.
    dirs=[]
    for i,j in itertools.combinations(train,2):
        if systems[i]==systems[j]:continue
        ij=pair_data(pairs,i,j);a=rr[i][ij[:,0].astype(int)];b=rr[j][ij[:,1].astype(int)]
        est=pair_direction(a,b,np.sqrt(cal['focals'][i]*cal['focals'][j]))
        if est and est['inliers']>=5:dirs.append(dict(i=i,j=j,**est))
    if len(dirs)<4:raise ValueError('Too few training baseline directions')
    # initial_rotation indexes only the supplied training centers.
    Q,angle=initial_rotation(dirs,known)
    center=positions.mean(0);C={i:Q@(known[i]-center) for i in train}
    pos,tracks,edges=build_tracks(ds,pairs,train,systems,C,rr,cal,Q)
    negative,ntracks,nedges=build_tracks(ds,pairs,train,systems,{i:-c for i,c in C.items()},rr,cal,-Q)
    if len(negative)>len(pos):Q=-Q;C={i:-c for i,c in C.items()};pos,tracks,edges=negative,ntracks,nedges
    emit('initial_map',stars=len(pos),edges=edges,direction_pairs=len(dirs),direction_inliers=int((angle<5).sum()))
    if len(pos)<8:raise ValueError(f'Only {len(pos)} triangulated stars')
    p,updated,G,fscale,stats,R,f=bundle_adjust(pos,tracks,ds,train,C,cal)
    use=[k for k,t in enumerate(updated) if len({systems[i] for i,j in t})>=3]
    finaltracks=[updated[k] for k in use];p=p[use]
    if len(p)<8:raise ValueError('Too few stars after bundle adjustment')
    final=dict(points=p,tracks=finaltracks,Q=Q,center=center,G=G,fscale=fscale,training_indices=train,
        stats=dict(**stats,stars_before_adjustment=len(pos),stars=len(p),baseline_direction_pairs=len(dirs),
                   baseline_directions_within_5_deg=int((angle<5).sum())),training_rotations=R,training_focals=f)
    np.savez_compressed(folder/'map.npz',points=p,Q=Q,center=center,G=G,fscale=fscale,training_indices=train,training_rotations=R,training_focals=f)
    (folder/'tracks.json').write_text(json.dumps(finaltracks))
    (folder/'map_stats.json').write_text(json.dumps(final['stats'],indent=2))
    return final

def localize(ds,pairs,query,model,cal):
    train=model['training_indices'];lookup={tuple(o):s for s,t in enumerate(model['tracks']) for o in t}
    votes={}
    for i in train:
        for a,b,cost in pair_data(pairs,query,i):
            node=(i,int(b))
            if node in lookup:
                key=(int(a),lookup[node]);votes.setdefault(key,[]).append(float(cost))
    candidates=sorted([(len(v),-np.mean(v),q,s) for (q,s),v in votes.items()],reverse=True)
    usedq=set();useds=set();matches=[]
    for count,score,q,s in candidates:
        if q in usedq or s in useds or count<2:continue
        matches.append((q,s,count));usedq.add(q);useds.add(s)
    if len(matches)<8:return dict(valid=False,reason='Fewer than eight multi-view-supported query matches',query_matches=len(matches))
    qi=np.array([q for q,s,n in matches]);si=np.array([s for q,s,n in matches]);P=model['points'][si].astype(np.float64);uv=ds[f'p{query}'][qi].astype(np.float64)
    focal=float(cal['focals'][query]*model['fscale']);K=np.array([[focal,0,640],[0,focal,400],[0,0,1.]])
    cv2.setRNGSeed(922)
    ok,rv,tv,inliers=cv2.solvePnPRansac(P,uv,K,None,iterationsCount=3000,reprojectionError=3.,confidence=.999,flags=cv2.SOLVEPNP_AP3P)
    if not ok or inliers is None or len(inliers)<8:return dict(valid=False,reason='PnP has fewer than eight inliers',query_matches=len(matches))
    use=inliers[:,0];rv,tv=cv2.solvePnPRefineLM(P[use],uv[use],K,None,rv,tv)
    R=cv2.Rodrigues(rv)[0];C=-R.T@tv[:,0]
    expected=model['G']@cal['rotations'][query]
    rotation_error=float(np.degrees(Rotation.from_matrix(R@expected).magnitude()))
    projected,_=cv2.projectPoints(P,rv,tv,K,None);err=np.linalg.norm(projected[:,0]-uv,axis=1)
    valid=rotation_error<3 and np.isfinite(C).all() and np.median(err[use])<2
    world=model['Q'].T@C+model['center']
    return dict(valid=bool(valid),reason='ok' if valid else 'Pose consistency check failed',coordinate_ly=world.tolist(),
        query_matches=len(matches),inlier_matches=len(use),median_reprojection_px=float(np.median(err[use])),
        rotation_difference_deg=rotation_error,query_indices=qi.tolist(),star_indices=si.tolist(),inlier_indices=use.tolist(),
        projected_points=projected[:,0].tolist(),observed_points=uv.tolist(),rotation_world_to_camera=R.tolist(),
        center_map_frame=C.tolist(),focal=focal)
