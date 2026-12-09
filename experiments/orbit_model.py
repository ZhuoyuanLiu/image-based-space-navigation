"""Project timed Kepler orbits in the three session cameras and fit shared central GM."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
CENTER=np.array([1280.,800.])
LIGHT_SECOND_KM=299792.458
AU_KM=149597870.7
GM_SUN_KM3_S2=132712440041.9394
def kepler_xy(times,period,eccentricity,phase):
    mean=(2*np.pi*times/period+phase+np.pi)%(2*np.pi)-np.pi
    E=mean+.85*eccentricity*np.sign(np.sin(mean))
    for _ in range(20):
        E-=(E-eccentricity*np.sin(E)-mean)/(1-eccentricity*np.cos(E))
    return np.column_stack([np.cos(E)-eccentricity,
                            np.sqrt(1-eccentricity**2)*np.sin(E),np.zeros(len(times))])


def unpack(z):
    period=np.exp(z[0]); e=z[1]; phase=z[2]; f=np.exp(z[3])
    k=np.exp(z[4:7])
    rots=Rotation.from_rotvec(z[7:16].reshape(3,3)).as_matrix()
    a=np.exp(z[16]) if len(z)>16 else 1.
    return period,e,phase,f,k,rots,a


def predict(z,times,groups):
    period,e,phase,f,k,rots,a=unpack(z)
    xy=kepler_xy(times,period,e,phase)
    rotated=np.einsum('nij,nj->ni',rots[groups],xy)
    camera=rotated.copy()
    camera[:,2]+=1/k[groups]
    pixels=f*camera[:,:2]/camera[:,2,None]+CENTER
    ranges=a*np.linalg.norm(camera,axis=1)
    return pixels,ranges

def predict_joint(z,data):
    period,e,phase,f,k,rots,a=unpack(z[:17])
    result={}
    result['A']=predict(z[:17],data['A']['t'],data['A']['g'])
    for j,label in enumerate(['B','C']):
        q=z[17+6*j:23+6*j]
        ratio=np.exp(q[0]);P=period*ratio**1.5
        Q=Rotation.from_rotvec(q[3:]).as_matrix()
        r=kepler_xy(data[label]['t'],P,q[1],q[2])@Q.T*a*ratio
        camera=np.einsum('nij,nj->ni',rots[data[label]['g']],r)
        camera[:,2]+=a/k[data[label]['g']]
        pixels=f*camera[:,:2]/camera[:,2,None]+[1280,800]
        result[label]=(pixels,np.linalg.norm(camera,axis=1))
    return result


def residual(z,data,mode):
    predictions=predict_joint(z,data)
    errors=[]
    for label in ['A','B','C']:
        pp,rr=predictions[label]
        errors.extend(((pp-data[label]['pixels'])/data[label]['sigma']).ravel())
        if label=='A':
            mask=np.ones(len(rr),bool) if mode=='all_ranges' else np.arange(len(rr))==0
            errors.extend((rr[mask]-data[label]['ranges'][mask])/.035)
    return np.array(errors)


def solve(initial,data,mode):
    lower=np.r_[np.log(3),0.,-100.,np.log(300),np.log([.01]*3),[-np.inf]*9,np.log(.05),
                np.tile([np.log(.3),0.,-100.,-np.inf,-np.inf,-np.inf],2)]
    upper=np.r_[np.log(200),.99,100.,np.log(15000),np.log([.9]*3),[np.inf]*9,np.log(50),
                np.tile([np.log(8.),.99,100.,np.inf,np.inf,np.inf],2)]
    return least_squares(residual,initial,args=(data,mode),bounds=(lower,upper),
                         loss='soft_l1',f_scale=2,x_scale='jac',max_nfev=1000,
                         ftol=1e-9,xtol=1e-9,gtol=1e-9)


def details(z,data):
    P,e,phase,f,k,rots,a=unpack(z[:17])
    predictions=predict_joint(z,data)
    out={'parameters':z.tolist(),'focal_px':float(f),'mass_solar':float((2*np.pi/(P*3600))**2*(a*LIGHT_SECOND_KM)**3/GM_SUN_KM3_S2),
         'observer_distances_light_seconds':(a/k).tolist(),
         'viewing_angles_to_A_normal_deg':np.degrees(np.arccos(np.clip(np.abs(rots[:,2,2]),0,1))).tolist(),
         'orbits':{}}
    for i,label in enumerate(['A','B','C']):
        if label=='A':
            period=P;ecc=e;semi=a;Q=np.eye(3);mean_phase=phase
        else:
            q=z[17+6*(i-1):23+6*(i-1)]
            period=P*np.exp(q[0])**1.5;ecc=q[1];semi=a*np.exp(q[0])
            Q=Rotation.from_rotvec(q[3:]).as_matrix()
            mean_phase=q[2]
        pp,rr=predictions[label]
        anomaly=mean_phase
        for _ in range(15):
            anomaly-=(anomaly-ecc*np.sin(anomaly)-mean_phase)/(1-ecc*np.cos(anomaly))
        basis=rots[0]@Q
        position=basis@np.array([np.cos(anomaly)-ecc,np.sqrt(1-ecc**2)*np.sin(anomaly),0.])*semi*LIGHT_SECOND_KM
        velocity=basis@np.array([-np.sin(anomaly),np.sqrt(1-ecc**2)*np.cos(anomaly),0.])*semi*LIGHT_SECOND_KM*2*np.pi/(period*3600)/(1-ecc*np.cos(anomaly))
        normal=basis[:,2]
        node=np.cross([0.,0.,1.],normal)
        node/=np.linalg.norm(node)
        omega=np.degrees(np.arctan2(np.dot(np.cross(node,basis[:,0]),normal),np.dot(node,basis[:,0])))%360
        out['orbits'][label]=dict(period_hours=float(period),semimajor_axis_AU=float(semi*LIGHT_SECOND_KM/AU_KM),
                                  semimajor_axis_km=float(semi*LIGHT_SECOND_KM),eccentricity=float(ecc),
                                  pixel_rms=float(np.sqrt(np.mean((pp-data[label]['pixels'])**2))),
                                  photos=len(pp),predicted_pixels=pp.tolist(),predicted_ranges_light_seconds=rr.tolist(),
                                  state_position_km=position.tolist(),state_velocity_km_s=velocity.tolist(),
                                  orbit_normal_first_camera_frame=normal.tolist(),
                                  inclination_local_deg=float(np.degrees(np.arccos(np.clip(normal[2],-1,1)))),
                                  ascending_node_local_deg=float(np.degrees(np.arctan2(node[1],node[0]))%360),
                                  argument_of_periapsis_local_deg=float(omega),
                                  mean_anomaly_at_epoch_deg=float(np.degrees(mean_phase)%360),
                                  periapsis_km=float(semi*LIGHT_SECOND_KM*(1-ecc)),
                                  apoapsis_km=float(semi*LIGHT_SECOND_KM*(1+ecc)),
                                  mutual_inclination_to_A_deg=float(np.degrees(np.arccos(np.clip(Q[2,2],-1,1)))))
    out['range_rms_ls']=float(np.sqrt(np.mean((predictions['A'][1]-data['A']['ranges'])**2)))
    return out
