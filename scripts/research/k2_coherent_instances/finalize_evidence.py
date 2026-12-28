"""Finalize actual alpha comparisons and source/provenance/hash ledger for C2."""
from pathlib import Path
import json,sys,subprocess,hashlib
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[3];W=ROOT/'artifacts/tmp_probes/k2_coherent_instances_20261228';R=ROOT/'artifacts/gate_reports/k2_coherent_instances_20261228';sys.path.insert(0,str(ROOT/'scripts/research/k2_upv'))
from common import sha,write_json

def main():
 p=ROOT/'datasets/bistro/objects/natural/bushes/buxus/buxus_diff.dds';q=ROOT/'datasets/bistro/objects/natural/bushes/buxus/buxus_ddna.dds';raw=np.array(Image.open(p).convert('RGBA'));rec=np.load(W/'mat207_decoded_9plus_alpha.npy',mmap_mode='r');a=(raw[:,:,3]>=128).astype(np.uint8)*255;b=(rec[:,:,9]>=128).astype(np.uint8)*255
 for name,x in [('original',a),('reconstruction',b)]:
  im=Image.fromarray(x);im.save(R/f'alpha_{name}_native.png',compress_level=1);im.resize((1024,1024),Image.Resampling.LANCZOS).save(R/f'alpha_{name}_display.png')
 sheet=Image.new('L',(2048,1024));sheet.paste(Image.fromarray(a).resize((1024,1024),Image.Resampling.LANCZOS),(0,0));sheet.paste(Image.fromarray(b).resize((1024,1024),Image.Resampling.LANCZOS),(1024,0));sheet.save(R/'alpha_AB_display.png')
 r=json.loads((R/'semantic_sprite_result.json').read_text('utf-8'));local=json.loads((R/'local_decode_witness.json').read_text('utf-8'));sift=json.loads((R/'sift_branch_witness.json').read_text('utf-8'));sam=[json.loads((R/x).read_text('utf-8')) for x in ('sam2_witness.json','sam2_witness_multiscale.json')]
 prereg=ROOT/'docs/research/20261228-k2-coherent-source-structures.md';orig=subprocess.check_output(['git','-c',f'safe.directory={ROOT.as_posix()}','show','7d15758:docs/research/20261228-k2-coherent-source-structures.md'],cwd=ROOT);assert prereg.read_bytes().startswith(orig)
 r['local_decode_witness']=local;r['alpha_AB']=str(R/'alpha_AB_display.png');r['alpha_native_files']={n:str(R/f'alpha_{n}_native.png') for n in ('original','reconstruction')};r['actual_source']['diffuse_DDS_SHA256']=sha(p);r['actual_source']['normal_DDS_SHA256']=sha(q)
 code_dir=ROOT/'scripts/research/k2_coherent_instances';r['source_provenance']=dict(pre_registered_commit='7d15758',prereg_sha256=hashlib.sha256(orig).hexdigest(),sam2_source='https://github.com/facebookresearch/sam2.git',sam2_commit='2b90b9f5ceec907a1c18123530e92e794ad901a4',checkpoint_source='https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt',checkpoint_sha256=sha(W/'sam2.1_hiera_tiny.pt'),sam2_license='Apache-2.0 (original author source LICENSE)',opencv_source='https://github.com/opencv/opencv',scipy_source='https://github.com/scipy/scipy',additional_isolated_dependencies={'hydra-core':'1.3.2','iopath':'0.1.10','omegaconf':'2.3.0','antlr4-python3-runtime':'4.9.3','portalocker':'3.2.0','PyYAML':'6.0.2','tqdm':'4.67.1','colorama':'0.4.6'},original_encoder_masks_only=[{'path':str(W/x),'sha256':sha(W/x)} for x in ('sam2_raw_rle.json','sam2_raw_rle_multiscale.json','sam2_accepted_masks_multiscale.npz')],local_code=[{'path':str(x),'sha256':sha(x)} for x in sorted(code_dir.glob('*.py'))]);
 # Exact human-visible paired render evidence, original / reconstruction and display hashes.
 r['image_hashes']=[dict(path=str(x),sha256=sha(x),bytes=x.stat().st_size) for x in sorted(R.glob('*.png'))]
 r['prior_mechanism_witnesses']={'sift_component_count':len(sift['components']),'sift_pair_candidates':sift['pair_witnesses'],'sam2_runs':[{k:v for k,v in x.items() if k!='raw_rows'} for x in sam],'sam2_full_masks_evidence':[str(R/'sam2_witness.json'),str(R/'sam2_witness_multiscale.json')]}
 r['decision']='CONTINUE_OPTIONAL_SEMANTIC_SPRITE_RESEARCH_SIGNAL_ONLY; REAL_RATE_AND_FULL_NINE_CHANNEL_PLUS_ALPHA achieved, but scoped visual degradation means NOT visual equivalent / NOT product. Avoid exact-mask conclusion; major errors are semantic branch/leaf attachment, canopy facets/normal distribution and coarse silhouette. No further sweep in this authorized round.'
 write_json(R/'summary.json',r);print('FINAL',R/'summary.json',r['packet']['packet_bytes'],r['packet']['sha256'],r['dists_quality']['primary_perceptual_metric'],flush=True)
if __name__=='__main__': main()