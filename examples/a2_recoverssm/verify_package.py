#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only verification of experimental source snapshot and recorded results."""
import ast,json,math
from pathlib import Path
from run_microbench import verified_source

root=Path(__file__).resolve().parent
assert len(verified_source()['files'])==10
for f in root.rglob('*.py'):
    ast.parse(f.read_text(),filename=str(f))
obj=json.loads((root/'validation/results.json').read_text())
for tp in ['tp1','tp2']:
    basic=obj['studies']['single_layer'][tp]
    assert basic['correct_cases']==basic['qualified_graph_cases']==3
    result=obj['studies']['continuous_48_layers'][tp]
    assert result['valid_cases']==2
    for x in result['cases']:
        assert x['status']=='ok' and x['correctness']['fused_vs_separate_all_layers']==48
        t=x['timing'];m=x['memory']
        native=t['native_graph_accept4']['wall']['median_ms']
        orig=t['recover_official_graph_accept4']['wall']['median_ms']
        fused=t['recover_fused_graph_accept4']['wall']['median_ms']
        assert math.isclose(native/fused,x['graph_speedup'],rel_tol=1e-12)
        assert math.isclose(orig/fused,x['fused_vs_official_speedup'],rel_tol=1e-12)
        saving=1-m['recover_2buffer_allocator_delta_bytes']/m['native_allocator_delta_bytes']
        assert .69<saving<.73
        print(tp,x['batch'],f'native={native:.2f}ms official={orig:.2f}ms fused={fused:.2f}ms state-saving={saving*100:.1f}%')
print('PASS: original source hashes, Python syntax, recorded measured results (CPU-only, not an NPU run).')
