"""bench/server.py: the speculative_config per SD method, the memory resolution, the vLLM argument list, and the
regexes that read the KV capacity out of a server log. No server is started here."""
import json
import math
import unittest
from pathlib import Path

import synth  # noqa: F401  (puts bench/ on sys.path)
import server

MODELS = '/models'


def sc(method, k=3, target='qwen3-8b', **kw):
    return server.spec_config(method, MODELS, k, target, **kw)


class SpecConfig(unittest.TestCase):
    def test_ar_has_no_speculative_config(self):
        self.assertIsNone(sc('ar'))

    def test_every_method_in_METHODS_is_buildable_on_the_8b_target(self):
        for m in server.METHODS:
            with self.subTest(method=m):
                c = sc(m)
                if m == 'ar':
                    self.assertIsNone(c)
                else:
                    self.assertEqual(c['num_speculative_tokens'], 3)
                    self.assertIn('method', c)

    def test_ngram_carries_the_lookup_window(self):
        for m in ('ngram', 'ngram_gpu'):
            with self.subTest(method=m):
                self.assertEqual(sc(m, k=4), dict(method=m, num_speculative_tokens=4,
                                                  prompt_lookup_max=4, prompt_lookup_min=2))

    def test_suffix_takes_only_the_draft_length(self):
        self.assertEqual(sc('suffix', k=8), dict(method='suffix', num_speculative_tokens=8))

    def test_draft_model_uses_the_shared_qwen3_0_6b_and_vllms_own_method_name(self):
        c = sc('draft', k=2)
        self.assertEqual(c['method'], 'draft_model')
        self.assertEqual(c['model'], str(Path(MODELS) / server.DRAFT))

    def test_head_methods_point_at_the_registered_checkpoint_of_the_target(self):
        self.assertEqual(sc('eagle3', target='qwen3-32b')['model'],
                         str(Path(MODELS) / server.TARGETS['qwen3-32b']['eagle3']))
        self.assertEqual(sc('dflash', k=8, target='qwen3-8b')['model'],
                         str(Path(MODELS) / server.TARGETS['qwen3-8b']['dflash']))

    def test_a_target_without_a_registered_head_is_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, 'no dflash drafter registered for qwen3-32b'):
            sc('dflash', k=8, target='qwen3-32b')

    def test_draft_model_overrides_the_registered_checkpoint(self):
        self.assertEqual(sc('eagle3', draft_model='other--head')['model'], str(Path(MODELS) / 'other--head'))

    def test_spec_extra_is_merged_last_so_a_plan_can_override_a_default(self):
        c = sc('ngram_gpu', spec_extra=dict(prompt_lookup_max=8, disable_by_batch_size=32))
        self.assertEqual(c['prompt_lookup_max'], 8)
        self.assertEqual(c['disable_by_batch_size'], 32)

    def test_an_unknown_method_raises(self):
        with self.assertRaises(ValueError):
            sc('eagle9')


class MemoryArgs(unittest.TestCase):
    def setUp(self):
        self.real = server.gpu_total_gib
        server.gpu_total_gib = lambda: 268.0  # a B300 as nvidia-smi reports it

    def tearDown(self):
        server.gpu_total_gib = self.real

    def test_a_fraction_passes_through_and_asks_nothing_of_the_card(self):
        server.gpu_total_gib = lambda: self.fail('the card must not be queried for a plain fraction')
        mem, total = server.memory_args(gpu_util=0.9)
        self.assertEqual((mem['gpu_util'], mem['num_gpu_blocks'], total), (0.9, None, None))

    def test_an_absolute_ceiling_becomes_a_fraction_of_the_cards_memory(self):
        mem, total = server.memory_args(gpu_util=0.9, gpu_mem_gib=22)
        self.assertEqual(total, 268.0)
        self.assertAlmostEqual(mem['gpu_util'], 22 / 268.0)

    def test_a_kv_token_cap_becomes_a_block_count_rounded_up(self):
        self.assertEqual(server.memory_args(kv_tokens=1000)[0]['num_gpu_blocks'], math.ceil(1000 / 16))
        self.assertEqual(server.memory_args(kv_tokens=1000, block_size=32)[0]['num_gpu_blocks'], math.ceil(1000 / 32))

    def test_an_explicit_block_count_is_kept(self):
        self.assertEqual(server.memory_args(num_gpu_blocks=600)[0]['num_gpu_blocks'], 600)


def args_of(**kw):
    base = dict(python='py', models=MODELS, method='ar', k=3, gpu_util=0.85, num_gpu_blocks=None, max_model_len=8192,
                max_num_seqs=256, port=8000)
    return server.build_args(**{**base, **kw})[0]


class BuildArgs(unittest.TestCase):
    def pair(self, args, flag):
        return args[args.index(flag) + 1]

    def test_the_served_name_is_the_target_key_so_the_client_needs_no_path(self):
        args = args_of(target='qwen3-8b-awq')
        self.assertEqual(self.pair(args, '--served-model-name'), 'qwen3-8b-awq')
        self.assertEqual(self.pair(args, '--model'), str(Path(MODELS) / server.TARGETS['qwen3-8b-awq']['path']))

    def test_dtype_defaults_to_auto_so_the_awq_weights_keep_fp16(self):
        self.assertEqual(self.pair(args_of(), '--dtype'), 'auto')
        self.assertEqual(self.pair(args_of(dtype='float16'), '--dtype'), 'float16')

    def test_prefix_caching_is_off_unless_asked_for(self):
        self.assertIn('--no-enable-prefix-caching', args_of())
        self.assertNotIn('--enable-prefix-caching', args_of())
        self.assertIn('--enable-prefix-caching', args_of(prefix_caching=True))

    def test_kv_dtype_block_size_and_block_override_reach_the_command(self):
        args = args_of(kv_cache_dtype='fp8', block_size=32, num_gpu_blocks=600)
        self.assertEqual(self.pair(args, '--kv-cache-dtype'), 'fp8')
        self.assertEqual(self.pair(args, '--block-size'), '32')
        self.assertEqual(self.pair(args, '--num-gpu-blocks-override'), '600')

    def test_cpu_offload_adds_the_native_connector_and_its_size(self):
        args = args_of(kv_offload_gib=64)
        self.assertEqual(self.pair(args, '--kv-offloading-backend'), 'native')
        self.assertEqual(self.pair(args, '--kv-offloading-size'), '64')

    def test_no_offload_flags_without_a_size(self):
        self.assertNotIn('--kv-offloading-backend', args_of())

    def test_the_speculative_config_is_passed_as_json_and_returned_for_the_record(self):
        args, spec = server.build_args(python='py', models=MODELS, method='eagle3', k=2, gpu_util=0.85,
                                       num_gpu_blocks=None, max_model_len=8192, max_num_seqs=256, port=8000)
        self.assertEqual(json.loads(args[args.index('--speculative-config') + 1]), spec)
        self.assertEqual(spec['num_speculative_tokens'], 2)

    def test_ar_passes_no_speculative_config(self):
        self.assertNotIn('--speculative-config', args_of())

    def test_extra_args_end_up_last_so_a_plan_can_add_anything(self):
        self.assertEqual(args_of(extra_args=['--enforce-eager'])[-1], '--enforce-eager')


class CapacityPatterns(unittest.TestCase):
    """The KV capacity is read back out of the server log, so the patterns are checked against real log lines."""
    LOG = ('INFO 10-22 03:11:02 [gpu_worker.py:298] Available KV cache memory: 11.04 GiB\n'
           'INFO 10-22 03:11:03 [kv_cache_utils.py:1087] GPU KV cache size: 84,608 tokens\n'
           'INFO 10-22 03:11:03 [kv_cache_utils.py:1091] Maximum concurrency for 8,192 tokens per request: 10.33x\n'
           'INFO 10-22 03:11:04 [core.py:214] # GPU blocks: 5288\n'
           'INFO 10-22 03:10:58 [default_loader.py:314] Model loading took 7.5635 GiB and 9.1 seconds\n')

    def found(self):
        import re
        out = {}
        for key, pat in server.CAPACITY_PATTERNS.items():
            m = re.findall(pat, self.LOG)
            if m:
                out[key] = m[-1]
        return out

    def test_every_pattern_matches_a_real_log_line(self):
        self.assertEqual(sorted(self.found()), sorted(server.CAPACITY_PATTERNS))

    def test_the_values_are_the_ones_compare_py_and_the_reports_quote(self):
        got = self.found()
        self.assertEqual(got['kv_cache_tokens'], '84,608')
        self.assertEqual(got['available_kv_gib'], '11.04')
        self.assertEqual(got['num_gpu_blocks'], '5288')
        self.assertEqual(got['model_weights_gib'], '7.5635')

    def test_max_concurrency_keeps_both_numbers_of_its_line(self):
        # the pattern has two groups, so findall yields a pair; server.json records both
        self.assertEqual(tuple(self.found()['max_concurrency']), ('8,192', '10.33'))

    def test_the_last_match_wins_so_a_restart_inside_one_log_is_not_mixed_in(self):
        self.LOG = self.LOG + 'INFO [kv_cache_utils.py:1087] GPU KV cache size: 16,384 tokens\n'
        self.assertEqual(self.found()['kv_cache_tokens'], '16,384')


if __name__ == '__main__':
    unittest.main()
