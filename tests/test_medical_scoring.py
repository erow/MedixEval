import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import eval as runner
import utils
from medical_scoring import DIRECT_MAX_WORDS, DIRECT_SYSTEM, PV_SYSTEM, rule_score


class MedicalBenchmarksTest(unittest.TestCase):
    def test_system_prompt_modes_and_caps_generation(self):
        requests = []
        class Client:
            def __init__(self, **kwargs):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
            def create(self, **kwargs):
                requests.append(kwargs)
                choice = SimpleNamespace(message=SimpleNamespace(content='<answer>yes</answer>', reasoning_content=None),
                                         finish_reason='stop')
                return SimpleNamespace(choices=[choice], usage=None)
        with patch.object(utils, 'OpenAI', Client), patch.dict(os.environ,
                {'MEDIX_SYSTEM_PROMPT_MODE': 'direct', 'FORCE_THINK': '1'}, clear=True):
            utils.generate({'question': 'Is there an opacity?', 'image': None}, 'test/model')
        self.assertEqual(requests[-1]['messages'][0]['content'][0]['text'], DIRECT_SYSTEM)
        self.assertEqual(DIRECT_MAX_WORDS, 87 + 10)
        self.assertIn('at most 97 words', DIRECT_SYSTEM)
        self.assertEqual(requests[-1]['max_tokens'], 2048)
        self.assertEqual(requests[-1]['messages'][-1]['content'][0]['text'], 'Is there an opacity?')
        with patch.object(utils, 'OpenAI', Client), patch.dict(os.environ,
                {'MEDIX_SYSTEM_PROMPT_MODE': 'pv', 'FORCE_THINK': '0'}, clear=True):
            utils.generate({'question': 'Is there an opacity?', 'image': None}, 'test/model')
        self.assertEqual(requests[-1]['messages'][0]['content'][0]['text'], PV_SYSTEM)
        self.assertEqual(requests[-1]['max_tokens'], 2048)
        with patch.object(utils, 'OpenAI', Client), patch.dict(os.environ,
                {'MEDIX_SYSTEM_PROMPT_MODE': 'no', 'FORCE_THINK': '0'}, clear=True):
            utils.generate({'question': 'Is there an opacity?', 'image': None}, 'test/model')
        self.assertEqual(len(requests[-1]['messages']), 1)
        self.assertEqual(requests[-1]['max_tokens'], 2048)

    def test_pv_prompt_matches_medvlm_protocol(self):
        source = (Path(__file__).resolve().parents[2] / 'MedVLM/medvlm/evaluation/prompts/v4_ablation_PV.txt').read_text().strip()
        self.assertEqual(PV_SYSTEM, source)

    def test_rule_direct_answer_cases(self):
        cases = [
            ({'answer_label': 'B', 'answer': 'Effusion'}, '<answer>Option B</answer>', 1, 1.0),
            ({'answer_label': 'B', 'answer': 'Effusion'}, '<answer>Effusion</answer>', 0, 0.0),
            ({'answer': 'Left kidney'}, '<answer>The left kidney.</answer>', 1, 1.0),
            ({'answer': 'no'}, '<answer>No.</answer>', 1, 1.0),
        ]
        for sample, response, correct, f1 in cases:
            with self.subTest(response=response):
                actual = rule_score({**sample, 'response': response})
                self.assertEqual(actual['score'], correct)
                self.assertEqual(actual['token_f1'], f1)

    def test_medqa_loader_keeps_option_label_and_count(self):
        row = {'sent1': 'Question?', 'sent2': 'Context.', 'ending0': 'A0', 'ending1': 'B1',
               'ending2': 'C2', 'ending3': 'D3', 'label': 2}
        config = {'path': 'local', 'split': 'test', 'question_column': ['sent1', 'sent2'],
                  'answer_id': 'label', 'choices_column': ['ending0', 'ending1', 'ending2', 'ending3'],
                  'expected_count': 1}
        with tempfile.TemporaryDirectory() as temp, patch.object(utils, 'load_dataset', return_value={'test': [row]}), \
                patch.object(utils, 'tqdm', side_effect=lambda rows: rows):
            previous = os.getcwd()
            try:
                os.chdir(temp)
                samples = utils.load_dataset_with_params(config, 'medbench_medqa')
            finally:
                os.chdir(previous)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]['answer_label'], 'C')
        self.assertEqual(samples[0]['answer'], 'C2')
        self.assertIn('C: C2', samples[0]['question'])

    def test_rule_only_pipeline_and_incomplete_coverage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = root / 'tasks.yaml'
            config.write_text('medical:\n  medbench_vqa_rad:\n    expected_count: 2\n')
            out = root / 'results' / 'trial'
            out.mkdir(parents=True)
            (out / 'trial.jsonl').write_text(json.dumps({'id': 'medbench_vqa_rad_0', 'question': 'Where?',
                'answer': 'left kidney', 'response': '<answer>Left kidney</answer>'}) + '\n')
            argv = ['eval.py', '--config', str(config), '--tasks', 'medical', '--output_dir', str(root / 'results'),
                    '--model', 'test/model', '--run_name', 'trial', '--evaluate', '--score', '--judges', 'rule']
            with patch.object(sys, 'argv', argv), self.assertRaises(SystemExit) as error:
                runner.main()
            self.assertEqual(error.exception.code, 1)
            judged = utils.load_jsonl(out / 'trial_eval_rule.jsonl')
            self.assertEqual(judged[0]['evaluation']['score'], 1)
            self.assertEqual(judged[0]['judge']['method'], 'rule')
            self.assertFalse((out / 'trial_score.txt').exists())

    def test_embedding_judgment_is_separate_and_resumable(self):
        import numpy as np
        class Encoder:
            def __init__(self, *args, **kwargs):
                pass
            def encode(self, texts, **kwargs):
                return np.array([[1., 0.] if text == 'same' else [0., 1.] for text in texts])
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, {'sentence_transformers': types.SimpleNamespace(SentenceTransformer=Encoder)}):
            path = str(Path(temp) / 'embedding.jsonl')
            rows = [{'id': 'a_0', 'answer': 'same', 'response': '<answer>same</answer>'},
                    {'id': 'a_1', 'answer': 'same', 'response': '<answer>different</answer>'}]
            runner.embedding_judgments(rows, path, 'fake-medical-encoder', 0.8, 2)
            runner.embedding_judgments(rows, path, 'fake-medical-encoder', 0.8, 2)
            judgments = utils.load_jsonl(path)
            self.assertEqual([x['evaluation']['score'] for x in judgments], [1, 0])
            self.assertEqual(len(Path(path).read_text().splitlines()), 2)

    def test_three_judgments_report_separately(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = root / 'tasks.yaml'
            config.write_text('medical:\n  medbench_vqa_rad:\n    expected_count: 1\n')
            out = root / 'results' / 'trial'
            out.mkdir(parents=True)
            original = {'id': 'medbench_vqa_rad_0', 'question': 'Where?', 'answer': 'left kidney',
                        'response': '<answer>left kidney</answer>'}
            (out / 'trial.jsonl').write_text(json.dumps(original) + '\n')
            for method, score in [('llm', 1), ('embedding', 0), ('rule', 1)]:
                suffix = '' if method == 'llm' else '_' + method
                row = {**original, 'evaluation': {'score': score}, 'judge': {'method': method}}
                (out / f'trial_eval{suffix}.jsonl').write_text(json.dumps(row) + '\n')
            argv = ['eval.py', '--config', str(config), '--tasks', 'medical', '--output_dir',
                    str(root / 'results'), '--model', 'test/model', '--run_name', 'trial', '--score',
                    '--judges', 'llm', 'embedding', 'rule']
            with patch.object(sys, 'argv', argv):
                runner.main()
            report = (out / 'trial_score.txt').read_text()
            self.assertIn('embedding', report)
            self.assertIn('rule', report)
            self.assertIn('llm', report)
