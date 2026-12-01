# SPDX-License-Identifier: Apache-2.0
import copy,unittest,contextlib,io
from dataclasses import replace
from test_tp2_grouping import allocator_with_pinned_source,C
@unittest.skipUnless(__import__("os").environ.get("C8_TEST_VLLM_SOURCE"), "requires pinned upstream source")
class ManagerSync(unittest.TestCase):
 def setUp(self):
  self.out=contextlib.redirect_stdout(io.StringIO());self.out.__enter__();self.addCleanup(self.out.__exit__,None,None,None)
  self.m,self.cfg,self.specs,*_=allocator_with_pinned_source(2)
 def stale(self,b=16,m=16):
  c=self.cfg.cache_config;c.block_size=b;c.mamba_block_size=m;c.user_specified_block_size=False;c.user_specified_mamba_block_size=False;return c
 def test_auto_stale(self):
  for b,m in [(16,16),(128,128),(16,None)]:
   c=self.stale(b,m);groups=C.plan_groups(self.m,self.cfg,self.specs);self.assertEqual((c.block_size,c.mamba_block_size),(1664,1664));self.assertEqual(len(groups),4)
 def test_bad_spec_no_mutation(self):
  c=self.stale();bad=dict(self.specs);bad[C.DRAFT]=replace(bad[C.DRAFT],num_kv_heads=4)
  with self.assertRaises(RuntimeError):C.plan_groups(self.m,self.cfg,bad)
  self.assertEqual((c.block_size,c.mamba_block_size),(16,16))
 def test_reject_explicit(self):
  for key in ['user_specified_block_size','user_specified_mamba_block_size']:
   c=self.stale();setattr(c,key,True)
   with self.assertRaises(RuntimeError):C.plan_groups(self.m,self.cfg,self.specs)
   self.assertEqual(c.block_size,16)
 def test_reject_unknown(self):
  c=self.stale(64,64)
  with self.assertRaises(RuntimeError):C.plan_groups(self.m,self.cfg,self.specs)
 def test_tp1_bad_block_remains_rejected(self):
  m,cfg,specs,*_=allocator_with_pinned_source(1);cfg.cache_config.block_size=16
  with self.assertRaises(RuntimeError):C.plan_groups(m,cfg,specs)
