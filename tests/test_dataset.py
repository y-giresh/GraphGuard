import torch
from src.data.dataset import load_elliptic, TRAIN_LAST_STEP


def test_masks_do_not_overlap():
    data = load_elliptic()
    assert not (data.train_mask & data.test_mask).any()


def test_split_is_temporal():
    data = load_elliptic()
    assert data.time_step[data.train_mask].max() <= TRAIN_LAST_STEP
    assert data.time_step[data.test_mask].min() > TRAIN_LAST_STEP


def test_unlabeled_nodes_excluded():
    data = load_elliptic()
    assert (data.y[data.train_mask] != 2).all()
    assert (data.y[data.test_mask] != 2).all()
    
def test_time_steps_range():
    data = load_elliptic()
    assert data.time_step.min() == 1
    assert data.time_step.max() == 49


def test_test_set_is_substantial():
    data = load_elliptic()
    n_train = int(data.train_mask.sum())
    n_test = int(data.test_mask.sum())
    assert n_test > 0.15 * (n_train + n_test)
    assert (data.y[data.test_mask] == 1).sum() > 100