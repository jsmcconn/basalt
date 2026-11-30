import json
import multiprocessing
from pathlib import Path
import tempfile
import unittest

from test_checkpoint import CompleteSetTest, bf16, write_safetensors
import numpy as np
import checkpoint as C
import model_sections as S
from model_file import ModelFile, ModelWriter
from swift_repack import PLE, repack


class SwiftRepackTest(unittest.TestCase):
    def test_independent_and_combined_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            rng = np.random.default_rng(40)
            cfg = json.loads(json.dumps(CompleteSetTest.CFG))
            cfg['text_config']['split_ngram_parts'] = 2
            (d / 'config.json').write_text(json.dumps(cfg))
            raw = CompleteSetTest.tensors()
            name = 'blk.1.attn_q.weight'
            src = 'model.language_model.layers.1.self_attn.q_proj.weight'
            matrix = (rng.integers(-50, 50, size=(4, 256)) / 32).astype(np.float32)
            raw[src] = ('BF16', matrix.shape, bf16(matrix).tobytes())
            write_safetensors(d / 'model-layer-00000.safetensors', raw)
            stem = 'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.'
            rows = (rng.integers(-60, 60, size=(9, S.PLE_DIM)) / 32).astype(np.float32)
            for shard, part in [(1, rows[4:]), (0, rows[:4])]:
                write_safetensors(d / f'embedding-{1-shard}.safetensors', {
                    f'{stem}shard_{shard}.weight': ('BF16', part.shape, bf16(part).tobytes())})
            old = d / 'base.basalt'
            dense = C.CheckpointDense(C.Checkpoint(d), q6k=True)
            with multiprocessing.Pool(2) as pool:
                q6 = b''.join(dense.chunks(name, pool))
            q8 = S.q8_0(rows.reshape(-1))
            w = ModelWriter(str(old))
            w.add_bytes('experts', b'original expert bytes')
            w.add_bytes('dense.index', b'original dense index')
            offsets = w.add_parts('gguf', [q6, b'test', q8])
            t = {name: {'type': 'Q6_K', 'type_id': 14, 'bytes': len(q6), 'shape': [256, 4], 'offset': offsets[0]},
                 'unchanged.weight': {'type': 'F32', 'type_id': 0, 'bytes': 4, 'shape': [1], 'offset': offsets[1]},
                 PLE: {'type': 'Q8_0', 'type_id': 8, 'bytes': len(q8), 'shape': [S.PLE_DIM, 9], 'offset': offsets[2]}}
            meta = {'gguf_kv': {'general.architecture': 'qwen4exp', 'general.file_type': 18}, 'tensors': t,
                    'checkpoint': {'dense': {'projections': 'Q6_K'}}, 'conversions': {'tensors': [{'name': PLE}]}}
            w.add_bytes('meta', json.dumps(meta).encode())
            w.close()
            for ple, dense_q8 in ((True, False), (False, True), (True, True)):
                out = d / f'{ple}-{dense_q8}.basalt'
                repack(old, d, out, ple, dense_q8, 2)
                m = ModelFile(str(out)); gg = m.read('gguf')
                nt = json.loads(m.read('meta'))['tensors']
                def tensor(k):
                    x = nt[k]; return gg[x['offset']:x['offset']+x['bytes']]
                self.assertEqual(m.read('experts'), b'original expert bytes')
                self.assertEqual(m.read('dense.index'), b'original dense index')
                self.assertEqual(tensor('unchanged.weight'), b'test')
                self.assertEqual(tensor(PLE), bf16(rows).tobytes() if ple else q8)
                self.assertEqual(tensor(name), S.q8_0(matrix.reshape(-1)) if dense_q8 else q6)
                self.assertEqual(nt[PLE]['type'], 'BF16' if ple else 'Q8_0')
                self.assertEqual(nt[name]['type'], 'Q8_0' if dense_q8 else 'Q6_K')


if __name__ == '__main__':
    unittest.main()
