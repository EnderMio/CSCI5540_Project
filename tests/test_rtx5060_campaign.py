"""Guards against measuring unchecked inputs or promoting incomplete smoke results."""
import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

from synth import ROOT
sys.path.insert(0, str(ROOT / 'scripts'))
from run_rtx5060_campaign import key, select_eligible
from verify_rtx5060_inputs import verify


class Selection(unittest.TestCase):
    def setUp(self):
        self.configs = [dict(name=f'{method}_{kv}', method=method, kv_cache_dtype=kv, rates=[0.25])
                        for kv in ['auto', 'fp8'] for method in ['ar', 'ngram_gpu', 'dflash']]
        self.entries = [dict(name=c['name'], healthy=True, cleanup_ok=True,
                             cells=[dict(returncode=0, validation={'ok': True, 'n': 8})]) for c in self.configs]

    def test_failed_baseline_excludes_only_its_kv_type(self):
        self.entries[0]['healthy'] = False
        allowed, _ = select_eligible({'servers': self.configs}, self.entries)
        self.assertTrue(allowed)
        self.assertEqual({k[1] for k in allowed}, {'fp8'})

    def test_dflash_awq_stays_diagnostic_even_if_it_starts(self):
        allowed, excluded = select_eligible({'servers': self.configs}, self.entries)
        self.assertNotIn('dflash', {k[0] for k in allowed})
        self.assertEqual(sum('diagnostic only' in x['reason'] for x in excluded), 2)

    def test_healthy_server_without_completed_requests_is_not_a_pass(self):
        self.entries[1]['cells'] = []
        allowed, _ = select_eligible({'servers': self.configs}, self.entries)
        self.assertNotIn(key(self.configs[1]), allowed)

    def test_suffix_cache_variants_are_selected_independently(self):
        for cache in [0, 10000]:
            self.configs.append(dict(name=f'suffix{cache}', method='suffix', rates=[0.25],
                                     spec_extra={'suffix_decoding_max_cached_requests': cache}))
            self.entries.append(dict(name=f'suffix{cache}', healthy=cache == 0, cleanup_ok=True,
                                     cells=[dict(returncode=0, validation={'ok': True})]))
        allowed, _ = select_eligible({'servers': self.configs}, self.entries)
        self.assertIn(key(self.configs[-2]), allowed)
        self.assertNotIn(key(self.configs[-1]), allowed)


class Inputs(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.models = Path(temp.name) / 'models'
        self.models.mkdir()
        sha = lambda b: hashlib.sha256(b).hexdigest()
        self.manifest = {'models': [], 'dataset': dict(repo='test/data', revision='datarev',
                         rows=1, bytes=4, sha256=sha(b'[{}]')),
                         'tokenizer': dict(source_repo='test/target', cross_check_repo='test/draft',
                                          tokenizer_json_sha256=sha(b'tokenizer'),
                                          tokenizer_config_sha256=sha(b'{}'))}
        revisions = ['test/data datarev']
        for repo in ['test/target', 'test/draft']:
            directory = self.models / repo.replace('/', '--')
            directory.mkdir()
            for name, data in [('model.safetensors', b'weights'), ('config.json', b'{}'),
                               ('tokenizer.json', b'tokenizer'), ('tokenizer_config.json', b'{}')]:
                (directory / name).write_bytes(data)
            self.manifest['models'].append(dict(repo=repo, revision='modelrev',
                 file=dict(path='model.safetensors', bytes=7, sha256=sha(b'weights'))))
            revisions.append(repo + ' modelrev')
        (self.models / 'REVISIONS.txt').write_text('\n'.join(revisions))
        self.data = Path(temp.name) / 'valid.json'
        self.data.write_bytes(b'[{}]')

    def test_valid_inputs_pass(self):
        self.assertTrue(verify(self.models, self.data, self.manifest)['passed'])

    def test_same_length_corruption_is_rejected(self):
        (self.models / 'test--target/model.safetensors').write_bytes(b'corrupt')
        self.assertFalse(verify(self.models, self.data, self.manifest)['passed'])

    def test_revision_and_unfinished_download_are_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest['models'][0]['revision'] = 'wrong'
        self.assertFalse(verify(self.models, self.data, manifest)['passed'])
        (self.models / 'test--draft/model.safetensors.aria2').write_bytes(b'pending')
        self.assertFalse(verify(self.models, self.data, self.manifest)['passed'])


if __name__ == '__main__':
    unittest.main()
