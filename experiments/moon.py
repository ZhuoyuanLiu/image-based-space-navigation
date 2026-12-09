"""Estimate lunar position from limb directions and registered stellar bearings."""
import csv,json
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
RADIUS=608.09625
PERIOD=546116.421378
FOCAL=1320.0
def unit_positions(labels):
    lat,lon = np.radians(np.array([(a,b) for a,b,_ in labels],dtype=float)).T
    return np.column_stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])


def evaluate(data, output):
    labels=list(csv.DictReader((data/'labels.csv').read_text().splitlines()))
    FILES=[Path(row['filename']) for row in labels]
    LABELS=[tuple(float(row[k]) if row[k] else None for k in ('latitude_deg','longitude_deg','hud_altitude_km')) for row in labels]
    IDS=[row['id'] for row in labels]
    TIMES=np.array([(datetime.strptime(p.stem[:14],'%Y%m%d%H%M%S')-datetime(2026,11,4)).total_seconds() for p in FILES])
    limbs=json.loads((data/'limb.json').read_text())
    pairs=json.loads((data/'star_pairs.json').read_text())
    truth=unit_positions(LABELS)
    alt=np.array([r[2] for r in LABELS],float)
    predictions=np.array([r['altitude_km'] for r in limbs])
    baseline=float(np.nanmedian(alt[:15]))
    metrics={'altitude':{'fixed_focal_px':FOCAL,'baseline_km':baseline,'new_frames':25,
                         'limb_median_error_km':float(np.median(np.abs(predictions[15:]-alt[15:]))),
                         'limb_mean_error_km':float(np.mean(np.abs(predictions[15:]-alt[15:]))),
                         'limb_max_error_km':float(np.max(np.abs(predictions[15:]-alt[15:]))),
                         'constant_median_error_km':float(np.median(np.abs(baseline-alt[15:]))),
                         'constant_mean_error_km':float(np.mean(np.abs(baseline-alt[15:])))}}
    rows=[]
    # Two new flight segments. First three labeled positions define each coordinate frame.
    for start,anchors,end in [(15,[15,16,17],25),(25,[26,27,28],40)]:
        rotations={start:np.eye(3)}
        edges=sorted([p for p in pairs if start<=p['i']<p['j']<end],key=lambda p:-p['count'])
        changed=True
        while changed:
            changed=False
            for edge in edges:
                i,j=edge['i'],edge['j']
                R=np.array(edge['rotation'])
                if i in rotations and j not in rotations:
                    rotations[j]=rotations[i]@R.T
                    changed=True
                elif j in rotations and i not in rotations:
                    rotations[i]=rotations[j]@R
                    changed=True
        if not all(i in rotations for i in anchors):
            metrics[f'segment_{start}']={'error':'Disconnected star graph'}
            continue
        q={i:-rotations[i]@np.array(limbs[i]['normal']) for i in rotations}
        phase=(TIMES-TIMES[start])*2*np.pi/PERIOD
        spin=Rotation.from_rotvec(np.column_stack([np.zeros(40),np.zeros(40),phase])).as_matrix()
        target=np.array([spin[i]@truth[i] for i in anchors])
        A=Rotation.align_vectors(np.array([q[i] for i in anchors]),target)[0].as_matrix()
        last=anchors[-1]
        # Forecast baseline fits a constant angular velocity to the anchor positions.
        velocity=Rotation.align_vectors(truth[anchors[-1:]],truth[anchors[:1]])[0].as_rotvec()/(TIMES[last]-TIMES[anchors[0]])
        for i in sorted(rotations):
            if i<=last or not np.all(np.isfinite(truth[i])):
                continue
            predicted=spin[i].T@A.T@q[i]
            angular=np.arccos(np.clip(predicted@truth[i],-1,1))
            naive=Rotation.from_rotvec(velocity*(TIMES[i]-TIMES[last])).apply(truth[last])
            naive_error=RADIUS*np.arccos(np.clip(naive@truth[i],-1,1))
            xyz=(RADIUS+predictions[i])*predicted
            xyz_true=(RADIUS+alt[i])*truth[i]
            rows.append(dict(id=IDS[i],filename=FILES[i].name,latitude_true=LABELS[i][0],longitude_true=LABELS[i][1],
                             latitude_pred=float(np.degrees(np.arcsin(predicted[2]))),
                             longitude_pred=float(np.degrees(np.arctan2(predicted[1],predicted[0]))),
                             altitude_pred_km=float(predictions[i]),altitude_true_km=float(alt[i]),
                             surface_error_km=float(RADIUS*angular),position_error_km=float(np.linalg.norm(xyz-xyz_true)),
                             motion_baseline_surface_error_km=float(naive_error)))
    metrics['position']={'test_count':len(rows),'anchors':['N01','N02','N03','N12','N13','N14'],
                          'median_surface_error_km':float(np.median([r['surface_error_km'] for r in rows])),
                          'max_surface_error_km':float(np.max([r['surface_error_km'] for r in rows])),
                          'median_3d_error_km':float(np.median([r['position_error_km'] for r in rows])),
                          'motion_baseline_median_surface_error_km':float(np.median([r['motion_baseline_surface_error_km'] for r in rows]))}
    (output/'metrics.json').write_text(json.dumps(metrics,indent=2))
    with (output/'predictions.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps(metrics,indent=2),flush=True)
