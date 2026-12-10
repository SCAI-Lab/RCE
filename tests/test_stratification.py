"""Subject-disjoint splits and the subject-IID batch sampler on synthetic data."""

import numpy as np

from rce.training import stratification as S


def _synthetic(seed=123, n_rows=20000, n_subj=300):
    rng = np.random.default_rng(seed)
    ds_of_subj = rng.integers(0, 3, n_subj)
    subj_of_row = rng.integers(0, n_subj, n_rows)
    subj_of_row = np.concatenate([subj_of_row, np.full(4000, 7), np.full(2500, 11)])
    ds = ds_of_subj[subj_of_row]
    index = np.zeros((len(subj_of_row), 6), dtype=np.int64)
    index[:, 1] = ds
    index[:, 2] = subj_of_row
    # pylint: disable-next=unsupported-binary-operation
    packed = (ds.astype(np.int64) << 32) | subj_of_row
    sbp = rng.normal(0, 15, len(subj_of_row))
    sbp[rng.random(len(subj_of_row)) < 0.02] = np.nan
    return index, packed, ds, sbp


class _Dataset:
    def __init__(self, index, packed):
        self.rows = np.arange(len(index))
        self.index = index
        self.packed_subject_ids = packed
        self.dataset_id_col = 1
        self.dataset_name_map = {}


def test_split_is_subject_disjoint_and_covers_every_row():
    index, packed, ds, sbp = _synthetic()
    rows = np.arange(len(index))
    tr, va, te = S.stratify_by_subjects(
        index, rows, sbp, seed=42, n_bins=10, subject_ids=packed, dataset_ids=ds
    )
    assert len(tr) + len(va) + len(te) == len(rows)
    subj = [set(packed[x]) for x in (tr, va, te)]
    assert (
        subj[0].isdisjoint(subj[1]) and subj[0].isdisjoint(subj[2]) and subj[1].isdisjoint(subj[2])
    )


def test_split_is_deterministic_in_the_seed():
    index, packed, _, sbp = _synthetic()
    rows = np.arange(len(index))
    a = S.stratify_by_subjects(index, rows, sbp, seed=42, n_bins=10, subject_ids=packed)
    b = S.stratify_by_subjects(index, rows, sbp, seed=42, n_bins=10, subject_ids=packed)
    c = S.stratify_by_subjects(index, rows, sbp, seed=43, n_bins=10, subject_ids=packed)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[0], c[0])


def test_sampler_batches_hold_one_segment_per_subject_and_are_reproducible():
    index, packed, _, _ = _synthetic()
    d = _Dataset(index, packed)
    sampler = S.SubjectIIDBatchSampler(d, batch_size=64, seed=5)
    sampler.set_epoch(0)
    epoch0 = [list(b) for b in sampler]
    assert len(epoch0) == sampler.num_batches
    for batch in epoch0:
        assert len(batch) == 64
        assert len(set(packed[batch])) == 64
    sampler.set_epoch(0)
    assert [list(b) for b in sampler] == epoch0
    sampler.set_epoch(1)
    assert [list(b) for b in sampler] != epoch0


def test_kfold_subject_folds_partition_the_subjects():
    subjects = np.arange(100)
    folds = S.kfold_subject_folds(subjects, k=5, seed=0)
    assert len(folds) == 5
    seen = np.concatenate([np.asarray(f) for f in folds])
    assert sorted(seen.tolist()) == subjects.tolist()
