"""Reproducible real packet byte receipt; token fixtures only, not quality."""
from pathlib import Path
import hashlib,json
import numpy
import zstandard
from packet import write_packet,Packet
from test_packet import example,reference,MODEL

ROOT=Path(__file__).resolve().parents[3]
W=ROOT/'artifacts/tmp_probes/k2_hierarchical_tokens_20261229/packet_format'
R=ROOT/'artifacts/gate_reports/k2_hierarchical_tokens_20261229'
W.mkdir(parents=True,exist_ok=True);R.mkdir(parents=True,exist_ok=True)
rows=[]
for ratio in (0,.25,.75):
 c,f,m,b,k=example(4096,4096,ratio)
 path=W/f'actual_tokens_{str(ratio).replace(".","p")}.oeghtk'
 row=write_packet(path,c,f,m,b,k,MODEL)
 p=Packet(path,expected_model_sha=MODEL)
 tests=[]
 for x,y in [(0,0),(1024,1024),(3840,3840)]:
  actual=p.page_tokens(x,y)
  expect=reference(c,f,m,x,y)
  assert all(numpy.array_equal(a,z) for a,z in zip(actual,expect))
  tests.append(dict(code_exact=True,**p.last_page_stats))
 row['independent_page_tests']=tests;rows.append(row)
out=dict(status='ACTUAL_PACKET_FORMAT_QUALIFIED_TOKEN_FIXTURES_ONLY',source='fixed deterministic random token fixtures, not material model latents',numpy=numpy.__version__,zstandard=zstandard.__version__,packet_source_sha256=hashlib.sha256(Path(__file__).with_name('packet.py').read_bytes()).hexdigest(),test_source_sha256=hashlib.sha256(Path(__file__).with_name('test_packet.py').read_bytes()).hexdigest(),rows=rows,scope='Real serialized bytes, actual independent local reads, exactly matching fixture tokens. Does not qualify model, material quality, Mip, GPU or product performance. Additional actual global model bytes are separate and not included.')
fp=R/'packet_format_qualification.json';fp.write_text(json.dumps(out,indent=2)+'\n','utf8',newline='\n')
print('PACKET_RECEIPT',fp,hashlib.sha256(fp.read_bytes()).hexdigest(),flush=True)
for r in rows:
 print('ACTUAL',r['fine_ratio'],r['actual_bytes'],r['actual_bpp'],r['raw_records'],r['zstd_records'],r['independent_page_tests'][0]['actual_record_read_bytes'],r['independent_page_tests'][0]['actual_cold_page_read_bytes'],flush=True)
