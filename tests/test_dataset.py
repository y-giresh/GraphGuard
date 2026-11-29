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