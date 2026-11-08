"""Offline checks for download integrity, interruption, and completion records."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

SCRIPT = Path(__file__).resolve().parents[1] / 'download_assets.py'
spec = importlib.util.spec_from_file_location('download_assets', SCRIPT)
downloader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(downloader)


class Downloads(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        self.revision = 'a' * 40
        self.payload = b'valid model content'
        self.asset = ('org/model', self.revision, 'model', 'models/org--model', None)
        self.entry = SimpleNamespace(rfilename='weights.bin', size=len(self.payload), blob_id=None,
                                     lfs=SimpleNamespace(sha256=hashlib.sha256(self.payload).hexdigest()))
        self.info = SimpleNamespace(sha=self.revision, siblings=[self.entry])
        self.client = SimpleNamespace(repo_info=Mock(return_value=self.info))
        self.hub = SimpleNamespace(HfApi=Mock(return_value=self.client), snapshot_download=Mock(),
                                   hf_hub_download=Mock())
        self.args = SimpleNamespace(endpoint='https://huggingface.co', scope='awq', retries=1, workers=2,
                                    no_proxy=False, cache_dir=self.work / 'shared-cache')
        self.snapshot = self.args.cache_dir / 'models--org--model/snapshots' / self.revision
        self.hub.snapshot_download.return_value = str(self.snapshot)
        self.file = self.snapshot / 'weights.bin'

    def run_download(self):
        with patch.dict(sys.modules, huggingface_hub=self.hub), patch.dict(os.environ), \
                patch.object(downloader, 'assets', return_value=[self.asset]), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return downloader.download(self.args, self.work, False)

    def test_dry_run_all_needs_no_network_and_creates_no_directories(self):
        target = self.work / 'unused'
        with patch.object(downloader, 'download', side_effect=AssertionError('must not download')), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(downloader.main(['all', '--dry-run', '--work-dir', str(target),
                                              '--cache-dir', str(self.args.cache_dir)]), 0)
        self.assertFalse(target.exists())
        self.assertFalse(self.args.cache_dir.exists())
        self.assertIn('Qwen/Qwen3-32B', output.getvalue())
        self.assertIn(downloader.DATA_REVISION, output.getvalue())
        self.assertEqual(len(downloader.assets('awq')), 5)
        self.assertEqual(len(downloader.assets('all')), 8)

    def test_default_cache_is_used_without_overriding_existing_hf_environment(self):
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(self.payload)
        def client(**kwargs):
            self.assertEqual(os.environ['HF_HOME'], '/existing/hf')
            self.assertEqual(os.environ['HF_HUB_CACHE'], '/existing/hf/hub')
            self.assertEqual(os.environ['HF_XET_CACHE'], '/existing/hf/xet')
            return self.client
        self.hub.HfApi.side_effect = client
        with patch.dict(os.environ, HF_HOME='/existing/hf', HF_HUB_CACHE='/existing/hf/hub',
                        HF_XET_CACHE='/existing/hf/xet'):
            self.assertEqual(self.run_download(), 0)
        kwargs = self.hub.snapshot_download.call_args.kwargs
        self.assertEqual(kwargs['cache_dir'], self.args.cache_dir)
        self.assertNotIn('local_dir', kwargs)

    def test_main_uses_environment_cache_unless_explicitly_overridden(self):
        with patch.object(downloader, 'default_cache_dir', return_value=self.args.cache_dir) as resolve, \
                contextlib.redirect_stdout(io.StringIO()) as output, patch.dict(os.environ):
            self.assertEqual(downloader.main(['--dry-run', '--work-dir', str(self.work / 'links')]), 0)
            resolve.assert_called_once_with()
        self.assertIn(str(self.args.cache_dir), output.getvalue())
        self.assertIn('models--Qwen--Qwen3-8B-AWQ/snapshots/', output.getvalue())
        self.assertFalse(self.args.cache_dir.exists())

    def test_mirror_never_receives_hugging_face_token(self):
        with patch.dict(os.environ, HF_TOKEN='secret'):
            self.assertEqual(downloader.token_for_endpoint('https://huggingface.co'), 'secret')
            self.assertIs(downloader.token_for_endpoint('https://hf-mirror.com'), False)
            self.assertIs(downloader.token_for_endpoint('https://huggingface.co.example.com'), False)

    def test_no_proxy_applies_before_client_creation(self):
        self.args.no_proxy = True
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(self.payload)
        def client(**kwargs):
            self.assertNotIn('HTTPS_PROXY', os.environ)
            self.assertNotIn('all_proxy', os.environ)
            return self.client
        self.hub.HfApi.side_effect = client
        with patch.dict(os.environ, HTTPS_PROXY='http://localhost:7890', all_proxy='socks5h://localhost:7890'):
            self.assertEqual(self.run_download(), 0)

    def test_wrong_revision_or_missing_dataset_file_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'revision'):
            downloader.expected_files(self.info, 'b' * 40, None)
        with self.assertRaisesRegex(ValueError, 'missing required'):
            downloader.expected_files(self.info, self.revision, ['valid.json'])

    def test_git_blob_hash_and_lfs_hash_both_validate_content(self):
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(self.payload)
        git_hash = hashlib.sha1(f'blob {len(self.payload)}\0'.encode() + self.payload).hexdigest()
        expected = dict(size=len(self.payload), hash_type='git-sha1', hash=git_hash)
        self.assertEqual(downloader.verify_file(self.file, expected), hashlib.sha256(self.payload).hexdigest())
        self.file.write_bytes(b'x' * len(self.payload))
        with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
            downloader.verify_file(self.file, expected)

    def test_corrupt_cached_file_is_repaired_before_success_marker(self):
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(b'x' * len(self.payload))
        self.hub.hf_hub_download.side_effect = lambda **kw: self.file.write_bytes(self.payload)
        self.assertEqual(self.run_download(), 0)
        self.assertTrue(self.hub.hf_hub_download.call_args.kwargs['force_download'])
        self.assertEqual(self.hub.hf_hub_download.call_args.kwargs['revision'], self.revision)
        records = json.loads((self.work / 'assets-manifest.json').read_text())['repositories']
        self.assertEqual(records['org/model']['files']['weights.bin']['sha256'], self.entry.lfs.sha256)
        self.assertEqual((self.work / 'models/REVISIONS.txt').read_text(), f'org/model {self.revision}\n')
        model_link = self.work / 'models/org--model'
        self.assertTrue(model_link.is_symlink())
        self.assertEqual(model_link.resolve(), self.snapshot)
        self.assertEqual((model_link / 'weights.bin').read_bytes(), self.payload)
        self.assertNotIn('local_dir', self.hub.hf_hub_download.call_args.kwargs)

    def test_dataset_is_cached_and_linked_as_valid_json(self):
        self.asset = ('org/model', self.revision, 'dataset', 'data/instructcoder', ['valid.json'])
        self.entry.rfilename = 'valid.json'
        self.snapshot = self.args.cache_dir / 'datasets--org--model/snapshots' / self.revision
        self.snapshot.mkdir(parents=True)
        (self.snapshot / 'valid.json').write_bytes(self.payload)
        self.hub.snapshot_download.return_value = str(self.snapshot)
        self.assertEqual(self.run_download(), 0)
        link = self.work / 'data/instructcoder/valid.json'
        self.assertTrue(link.is_symlink())
        self.assertEqual(link.resolve(), self.snapshot / 'valid.json')
        self.assertEqual(self.hub.snapshot_download.call_args.kwargs['allow_patterns'], ['valid.json'])

    def test_existing_local_model_directory_is_not_overwritten(self):
        old_file = self.work / 'models/org--model/keep.txt'
        old_file.parent.mkdir(parents=True)
        old_file.write_text('previous download')
        with self.assertRaisesRegex(FileExistsError, 'different --work-dir'):
            self.run_download()
        self.assertEqual(old_file.read_text(), 'previous download')
        self.hub.snapshot_download.assert_not_called()

    def test_interruption_invalidates_previous_success_without_deleting_partial_file(self):
        downloader.save_records(self.work, {'org/model': {'revision': self.revision}})
        partial = self.args.cache_dir / 'models--org--model/blobs/hash.incomplete'
        partial.parent.mkdir(parents=True)
        partial.write_bytes(b'partial')
        self.hub.snapshot_download.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.run_download()
        self.assertEqual((self.work / 'models/REVISIONS.txt').read_text(), '')
        self.assertEqual(partial.read_bytes(), b'partial')

    def test_failed_checksum_never_creates_success_marker(self):
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(b'x' * len(self.payload))
        self.assertEqual(self.run_download(), 1)
        self.assertEqual((self.work / 'models/REVISIONS.txt').read_text(), '')
        self.assertEqual(json.loads((self.work / 'assets-manifest.json').read_text())['repositories'], {})


if __name__ == '__main__':
    unittest.main()
