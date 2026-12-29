"""Source-only morphology descriptors for the anonymous actual author-field evidence.

These are encoder-side observations, not an independent quality judge or a
new codec. Use NumPy/SciPy for elementary physical and image statistics.
"""
import argparse, hashlib, json
from pathlib import Path

import numpy as np
from scipy import ndimage

COMMITMENT='c004618b89a5aa295ea821976ac40a86f762358d6d4c0493a54f2085ad438625'

def digest(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def file_digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def stat(a):
    return {'mean':float(a.mean(dtype=np.float64)), 'std':float(a.std(dtype=np.float64)),
            'p01_50_99':np.quantile(a,[.01,.5,.99]).tolist()}

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    manifest=json.loads((a.source/'manifest.json').read_text('utf8'))
    origin=json.loads((a.source/'source_only_observation_receipt.json').read_text('utf8'))
    assert manifest['sealed_truth_commitment_sha256']==origin['sealed_truth_commitment_sha']==COMMITMENT
    source=a.source/'named_actual_fields.npz';assert file_digest(source)==origin['actual_named_npz_sha']
    with np.load(source,allow_pickle=False) as z:
        fields={k:z[k] for k in z.files}
    for k,v in fields.items():
        assert tuple(v.shape)==tuple(manifest['fields'][k]['shape']) and digest(v)==manifest['fields'][k]['sha256_float32_c_order']
    n=fields['normal']*2.-1.;assert np.min(n[:,:,2])>.5
    # Tangent slope proxies, sign tied to source Blender tangent convention.
    # Ratios and spatial correlations do not assert world-space handedness.
    sx=-n[:,:,0]/n[:,:,2];sy=-n[:,:,1]/n[:,:,2];magnitude=np.hypot(sx,sy)
    luma=np.sum(fields['base_color']*np.asarray([.2126,.7152,.0722],np.float32),axis=-1)
    signals={'linear_luma':luma,'roughness':fields['roughness'][:,:,0],
             'specular':fields['specular'][:,:,0], 'slope_x':sx,'slope_y':sy,'slope_magnitude':magnitude}
    scale_records={}
    for sigma in (1.,4.,16.):
        derivatives={};smooth={}
        # Interior common exclusion avoids pretending the UV source border is periodic.
        sl=np.s_[64:-64,64:-64]
        for k,v in signals.items():
            gx=ndimage.gaussian_filter(v,sigma=sigma,order=(0,1),mode='reflect')[sl]
            gy=ndimage.gaussian_filter(v,sigma=sigma,order=(1,0),mode='reflect')[sl]
            vx=float(np.mean(gx*gx,dtype=np.float64));vy=float(np.mean(gy*gy,dtype=np.float64));co=float(np.mean(gx*gy,dtype=np.float64))
            eig,ev=np.linalg.eigh(np.array([[vx,co],[co,vy]]))
            direction=(float(np.degrees(np.arctan2(ev[1,-1],ev[0,-1])))+180.)%180.
            derivatives[k]={'gradient_energy_column':vx,'gradient_energy_row':vy,
                            'row_over_column':vy/max(vx,1e-30),'gradient_axis_deg_from_column':direction,
                            'tensor_larger_over_smaller_eigenvalue':float(eig[1]/max(eig[0],1e-30))}
            smooth[k]=ndimage.gaussian_filter(v,sigma=sigma,mode='reflect')[sl]
        def corr(x):
            C=np.corrcoef(np.stack([np.asarray(v,dtype=np.float64).ravel() for v in x.values()]))
            assert np.isfinite(C).all();return C.tolist()
        high={k:v[sl]-smooth[k] for k,v in signals.items()}
        scale_records[str(sigma)]={'directional_gradients':derivatives,'smooth_cross_field_correlation':corr(smooth),
                                   'highpass_cross_field_correlation':corr(high)}
    result={'scope':'Source-only physical morphology; not a visual score, compression success, hidden graph, or theory lower bound.',
            'source_commitment':COMMITMENT,'source_npz_sha':file_digest(source),'source_manifest_sha':file_digest(a.source/'manifest.json'),
            'signal_order':list(signals),'signal_statistics':{k:stat(v) for k,v in signals.items()},
            'slope_std_y_over_x':float(sy.std(dtype=np.float64)/sx.std(dtype=np.float64)),
            'coat':stat(fields['coat'][:,:,0]),'coat_roughness':stat(fields['coat_roughness'][:,:,0]),
            'scale_sigma_pixels':scale_records}
    assert not a.out.exists()
    a.out.write_bytes((json.dumps(result,indent=2,ensure_ascii=False)+'\n').encode('utf8'))
    print(json.dumps({'source_commitment':COMMITMENT,'slope_std_y_over_x':result['slope_std_y_over_x'],
                      'luma_directions':{k:v['directional_gradients']['linear_luma'] for k,v in scale_records.items()},
                      'normal_magnitude_directions':{k:v['directional_gradients']['slope_magnitude'] for k,v in scale_records.items()},
                      'actual_coat':result['coat'],'actual_coat_roughness':result['coat_roughness']},indent=2))

if __name__=='__main__':main()
