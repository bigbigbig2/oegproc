"""CPU-only actual lineage regression and two minimal tamper controls."""
import ast, shutil, tempfile, unittest
from pathlib import Path
import numpy as np
from PIL import Image
import historical_replay as h
class ActualReplayTests(unittest.TestCase):
    def test_cache_optional(self):
        self.assertEqual(h.audit_cache(Path('not-read.npy')),{'encoded_cache_comparison':'not_requested'})
        self.assertEqual(h.audit_cache(h.M/'candidate_actual.npy',h.M/'encoded_actual.npy')['independent_repeat_max'],0)
    def test_teacher_actual_and_tamper(self):
        h.verify('teacher')
        self.assertTrue(h.verify_teacher()['both_12_field_outputs_verified'])
        with tempfile.TemporaryDirectory() as d:
            x=Path(d);p=x/'base.npy';p.write_bytes(b'not verified')
            with self.assertRaisesRegex(ValueError,'SHA mismatch'): h.verify_teacher(base=p)
            for arm in ('matched','mismatched'):shutil.copytree(h.C/('inferred_'+arm),x/('inferred_'+arm))
            p=x/'inferred_matched/normal.png'
            with Image.open(p) as im:a=np.asarray(im).copy()
            a[0,0,0]^=1;Image.fromarray(a).save(p)
            with self.assertRaisesRegex(ValueError,'teacher output SHA mismatch'):h.verify_teacher(image_root=x)
    def test_assembly_relocation_sites(self):
        tree=ast.parse((h.C/'actual_teacher_diagnostic_assembly.py').read_text('utf-8-sig'))
        self.assertEqual(sum(isinstance(n,ast.BinOp) and ast.unparse(n) in ("D / n","D / ('full_diagnostic_' + which)") for n in ast.walk(tree)),2)
    def test_config_tamper(self):
        cfg=h.M/h.load(h.M/'model_manifest.json')['config_path']
        expected=h.load(h.PIN)['scopes']['matfusion'][cfg.relative_to(h.ROOT).as_posix()]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'config.json';p.write_bytes(cfg.read_bytes()+b' ')
            with self.assertRaisesRegex(ValueError,'SHA mismatch'):h.check(p,expected)
if __name__=='__main__':unittest.main()
