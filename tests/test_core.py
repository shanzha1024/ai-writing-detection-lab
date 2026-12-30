import unittest
import numpy as np
from writinglab.edits import transform, protected_fragments
from writinglab.metrics import choose_threshold, summarize, paired_effect
from writinglab.app import edit_request


class EditTests(unittest.TestCase):
    def test_preserves_protected_facts(self):
        original = '综上所述，2024年增长12.5%。引用[1]。“原话不修改”。见https://example.org/a。'
        for variant in ('original','punctuation','stock_prefaces','paragraphs','combined'):
            edited, log = transform(original, variant)
            self.assertEqual(protected_fragments(original), protected_fragments(edited))
            self.assertEqual(log['semantic_review'], 'not_performed_by_human')

    def test_changed_text_has_auditable_hash(self):
        text, log = transform('综上所述，应该核对来源。', 'stock_prefaces')
        self.assertEqual(text, '应该核对来源。')
        self.assertTrue(log['changed'])
        self.assertNotEqual(log['original_sha256'],log['edited_sha256'])

    def test_unknown_rule_rejected(self):
        with self.assertRaises(ValueError): transform('测试', 'optimize_score')

    def test_authorization_is_required(self):
        with self.assertRaises(ValueError): edit_request({'text':'测试','authorized':False})

    def test_source_is_declaration_not_verification(self):
        out = edit_request({'text':'自己撰写的段落。','authorized':True,'source':'self_written'})
        self.assertFalse(out['provenance']['source_verified'])
        self.assertEqual(out['provenance']['watermark_operations'],'none')


class MetricTests(unittest.TestCase):
    def test_threshold_ties_do_not_exceed_budget(self):
        y=np.array([0]*20+[1]*20); score=np.array([0.0]*20+[1.0]*20)
        t=choose_threshold(y,score,.05)
        self.assertLessEqual(float((score[y==0]>=t).mean()),.05)
        self.assertGreater(t,0)

    def test_confusion_matrix_definitions(self):
        out=summarize([0,0,1,1],[-1,1,-1,1],0)
        self.assertEqual([out[x] for x in ('tn','fp','fn','tp')],[1,1,1,1])
        self.assertEqual(out['fpr'],.5)

    def test_asr_excludes_baseline_misses(self):
        out=paired_effect([0,1,0,1],[-1,1,-1,-1],[-1,-1,-1,-1],0,['a','a','b','b'],20,7)
        self.assertEqual(out['asr_denominator'],1)
        self.assertEqual(out['asr'],1)
        self.assertEqual(out['bootstrap_unit'],'question_group')


if __name__=='__main__': unittest.main()
