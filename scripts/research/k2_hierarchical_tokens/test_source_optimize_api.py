"""CPU API qualification only, using artificial codebook and token fixtures.

No receiver model is instantiated, no material datasets are accessed.
"""
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from source_optimize import (
    frozen_quantizer, GlobalProxies, page_row_ids, spacing_lr, read_complete_tokens,
)
from packet import Packet,write_packet


class SourceControlAPI(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(291206)
        torch.set_num_threads(2)

    def test_original_frozen_book_ste_and_nearest_projection(self):
        book=torch.randn(32,8)
        q=frozen_quantizer(book)
        ids=torch.tensor([1,7,15,31]).reshape(1,2,2)
        x=F.embedding(ids,book).permute(0,3,1,2).contiguous().requires_grad_(True)
        y,idx,_=q(x,freeze_codebook=True)
        self.assertTrue(torch.equal(idx,ids))
        self.assertTrue(torch.equal(y,x))
        y.sum().backward()
        self.assertTrue(torch.equal(x.grad,torch.ones_like(x)))
        self.assertTrue(torch.equal(q.codebook,book))
        q.eval()
        src=torch.randn(1,8,3,4);v,idx,_=q(src,freeze_codebook=True)
        actual=torch.cdist(src.permute(0,2,3,1).reshape(-1,8),book).argmin(-1)
        self.assertTrue(torch.equal(actual,idx.reshape(-1)))
        self.assertTrue(torch.equal(v,F.embedding(idx,book).permute(0,3,1,2)))
        lr,spacing=spacing_lr(book)
        self.assertGreater(lr,0);self.assertGreater(spacing,0)

    def test_sparse_global_token_sharing_and_actual_packet_projection(self):
        rng=np.random.default_rng(71)
        # 1024x1024 = 4x4 macro grid, ensures non-touched rows exist.
        c=rng.integers(0,1024,(32,32),dtype=np.uint16)
        f=rng.integers(0,256,(64,64),dtype=np.uint8)
        m=np.zeros(f.shape,bool)
        for y in range(0,64,16):
            for x in range(0,64,16):
                mask=np.zeros(256,bool);mask[rng.choice(256,64,False)]=True
                m[y:y+16,x:x+16]=mask.reshape(16,16)
        cb=torch.randn(1024,64);fb=torch.randn(256,64)
        pr=GlobalProxies(c,f,m,cb,fb)
        qc,qf,mask=pr.page([(0,0),(256,0)],"cpu")
        self.assertEqual(qc.shape,(2,64,12,12));self.assertEqual(qf.shape,(2,64,24,24))
        self.assertEqual(mask.shape,(2,24,24))
        # Same stored wrapped global coordinates can appear in overlapping pages.
        before=pr.coarse.weight.detach().clone()
        pad=pr.fine.weight[0].detach().clone()
        opt=torch.optim.SparseAdam([pr.coarse.weight,pr.fine.weight],lr=.03)
        loss=qc.sum()+(qf*mask[:,None]).sum();loss.backward()
        cg=pr.coarse.weight.grad.coalesce();fg=pr.fine.weight.grad.coalesce()
        self.assertTrue(cg.is_sparse and fg.is_sparse)
        rows=torch.unique(cg.indices()[0]);self.assertLess(rows.numel(),before.shape[0])
        self.assertFalse(bool((fg.indices()[0]==0).any()))
        opt.step()
        untouched=torch.ones(before.shape[0],dtype=torch.bool);untouched[rows]=False
        self.assertTrue(torch.equal(before[untouched],pr.coarse.weight[untouched]))
        self.assertTrue(torch.equal(pad,pr.fine.weight[0]))
        self.assertTrue(torch.equal(pr.qc.codebook,cb));self.assertTrue(torch.equal(pr.qf.codebook,fb))
        nc,nf=pr.project(m)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"fixed.oeght";digest=hashlib.sha256(b"api-fixture").hexdigest()
            write_packet(path,nc,nf,m,np.zeros(9,np.uint8),np.zeros(9,bool),digest,qp_index=1)
            p=Packet(path,expected_model_sha=digest)
            cc,ff,mm=read_complete_tokens(p)
            np.testing.assert_array_equal(cc,nc);np.testing.assert_array_equal(ff,nf);np.testing.assert_array_equal(mm,m)
            self.assertEqual(p.qp_index,1)
            for x,y in [(0,0),(768,768),(256,512)]:
                a,b,k=p.page_tokens(x,y)
                yy=np.arange((y-64)//32,(y-64)//32+12)%32
                xx=np.arange((x-64)//32,(x-64)//32+12)%32
                np.testing.assert_array_equal(a,cc[yy[:,None],xx[None,:]])

    def test_zero_fine_mode_is_exactly_inactive(self):
        c=np.zeros((8,8),np.uint16);f=np.full((16,16),9,np.uint8);m=np.zeros(f.shape,bool)
        cb=torch.randn(1024,64);fb=torch.randn(256,64)
        p=GlobalProxies(c,f,m,cb,fb);a,b,k=p.page([(0,0)],"cpu")
        self.assertFalse(p.has_fine);self.assertFalse(k.any());self.assertFalse(b.any())
        a.sum().backward()
        cc,ff=p.project(m);np.testing.assert_array_equal(cc,c)
        self.assertFalse(ff.any())


if __name__=="__main__":unittest.main(verbosity=2)
