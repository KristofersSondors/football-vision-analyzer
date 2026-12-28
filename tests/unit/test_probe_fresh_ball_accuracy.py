import copy
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    'probe_fresh_ball_accuracy',
    Path(__file__).resolve().parents[2]/'scripts/probe_fresh_ball_accuracy.py',
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def report():
    rows = [dict(confidence_threshold=t,true_positives=tp,false_positives=fp,
                 false_negatives=137-tp,precision=tp/(tp+fp),recall=tp/137,
                 f1=2*tp/(137+tp+fp))
            for t,tp,fp in [(0.3,125,12),(0.6,119,3),(0.8,110,0)]]
    return dict(annotation_sha256='same',dataset={'images':140},
                evaluation_protocol={'iou_threshold':0.5},split='valid',
                best=rows[1],threshold_sweep=rows)


def test_false_positive_budgets_do_not_choose_unconstrained_recall():
    result = module.summarize({'a':report()})['results']['a']
    assert result['fp_budget_3']['true_positives'] == 119
    assert result['fp_budget_0']['true_positives'] == 110


def test_missing_feasible_threshold_is_not_reported_as_zero_errors():
    data=report()
    data['threshold_sweep']=data['threshold_sweep'][:1]
    assert module.summarize({'a':data})['results']['a']['fp_budget_3'] is None


def test_different_data_rejected():
    a=report(); b=copy.deepcopy(a); b['annotation_sha256']='changed'
    with pytest.raises(ValueError,match='mismatch'):
        module.summarize({'a':a,'b':b})
