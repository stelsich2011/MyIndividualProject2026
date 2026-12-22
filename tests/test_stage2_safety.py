import itertools
import unittest
import numpy as np
from oge_checker.answers import field_value
from oge_checker.ctc_search import prefix_beam_search
from oge_checker.recognize import recover_transcription
from unittest.mock import Mock


class Stage2Tests(unittest.TestCase):
    def test_prefix_search_matches_exhaustive_ctc_and_repetitions(self):
        scores=np.array([[.2,.8],[.7,.3],[.2,.8]])
        totals={}
        for path in itertools.product(range(2),repeat=3):
            text=''.join('A' for i,t in enumerate(path) if t and (i==0 or t!=path[i-1]))
            totals[text]=totals.get(text,0)+np.prod([scores[i,t] for i,t in enumerate(path)])
        beams=prefix_beam_search(scores,['','A'],10)
        for text,logprob in beams:
            self.assertAlmostEqual(np.exp(logprob),totals.get(text,0),places=6)
        self.assertEqual(beams[0][0],max(totals,key=totals.get))

    def test_imported_unconfirmed_draft_cannot_be_scored(self):
        field=dict(candidate='7',corrected_text='7',reviewed=False,status='needs_review')
        self.assertIsNone(field_value(field))
        field.update(reviewed=True,status='human_reviewed')
        self.assertEqual(field_value(field),'7')

    def test_review_transcription_is_blocked_even_if_legacy_status_is_recognized(self):
        field=dict(candidate='',status='recognized',transcription='7',transcription_requires_review=True)
        self.assertIsNone(field_value(field))

    def test_adaptive_consensus_cannot_override_the_scored_value(self):
        engine=Mock(adaptive_review=True,recover_for_review=True)
        engine.read.side_effect=[('17',.99),('17',.9)]
        field=dict(name='answer_01',candidate='11',warnings=['Модели OCR расходятся'],status='recognized')
        recover_transcription(field,np.full((48,160),255,np.uint8),False,engine)
        self.assertEqual(field['candidate'],'11')
        self.assertEqual(field['transcription'],'17')
        self.assertIsNone(field_value(field))
