"""--source_subjects: the subject filter applied after the usual source split."""

from types import SimpleNamespace

import numpy as np

from rce import main
from rce.training.dataset_new import ID_BITS


def _toy_base():
    """Six subjects (raw ids 10..15) of dataset 3, two rows each; rows 0..11."""
    raw_ids = np.repeat(np.arange(10, 16), 2)
    return SimpleNamespace(packed_subject_ids=(3 << ID_BITS) | raw_ids)


def _toy_split(rows):
    rows = np.asarray(rows)
    return rows[:4], rows[4:8], rows[8:]


def test_keep_subjects_after_split_keeps_only_the_listed_subjects(tmp_path):
    ids_file = tmp_path / "keep.npy"
    np.save(ids_file, np.array([10, 13, 15]))
    base = _toy_base()
    split_fn = main._keep_subjects_after_split(  # pylint: disable=protected-access  # under test
        _toy_split, base, str(ids_file), "toy"
    )
    train, val, test = split_fn(np.arange(12))
    assert train.tolist() == [0, 1]
    assert val.tolist() == [6, 7]
    assert test.tolist() == [10, 11]
    for part, full in zip((train, val, test), _toy_split(np.arange(12))):
        assert set(part.tolist()) <= set(full.tolist())


def test_reassign_subjects_after_split_moves_rows_and_drops_unlisted(tmp_path):
    split_file = tmp_path / "split.npz"
    # subject 15 is drawn but missing from the file
    np.savez(
        split_file,
        train_subject=np.array([12, 14]),
        val_subject=np.array([10]),
        test_subject=np.array([11, 13]),
    )
    split_fn = (
        main._reassign_subjects_after_split(  # pylint: disable=protected-access  # under test
            _toy_split, _toy_base(), str(split_file), "toy"
        )
    )
    train, val, test = split_fn(np.arange(12))
    assert sorted(train.tolist()) == [4, 5, 8, 9]
    assert sorted(val.tolist()) == [0, 1]
    assert sorted(test.tolist()) == [2, 3, 6, 7]
    assert not {10, 11} & set(np.concatenate([train, val, test]).tolist())


def test_oracle_split_after_split_puts_every_subject_in_every_part():
    base = SimpleNamespace(packed_subject_ids=(3 << ID_BITS) | np.repeat(np.arange(10, 14), 10))
    split_fn = main._oracle_split_after_split(  # pylint: disable=protected-access  # under test
        lambda r: (np.asarray(r)[:28], np.asarray(r)[28:34], np.asarray(r)[34:]), base, 42, "toy"
    )
    train, val, test = split_fn(np.arange(40))
    assert sorted(np.concatenate([train, val, test]).tolist()) == list(range(40))
    for part in (train, val, test):
        assert set(np.unique(base.packed_subject_ids[part]).tolist()) == set(
            np.unique(base.packed_subject_ids).tolist()
        )
    assert (len(train), len(val), len(test)) == (28, 4, 8)  # per subject 7 / 1 / 2 of 10 rows
    again = split_fn(np.arange(40))
    assert all(np.array_equal(a, b) for a, b in zip((train, val, test), again))


def test_target_oracle_split_flag_parses_and_defaults_off():
    parser = main.build_parser()
    assert parser.parse_args([]).target_oracle_split is False
    assert parser.parse_args(["--target_oracle_split"]).target_oracle_split is True


def test_oracle_split_label_does_not_change_the_split():
    base = SimpleNamespace(packed_subject_ids=(3 << ID_BITS) | np.repeat(np.arange(10, 14), 10))
    split = lambda r: (np.asarray(r)[:28], np.asarray(r)[28:34], np.asarray(r)[34:])  # noqa: E731
    source = main._oracle_split_after_split(
        split, base, 42, "toy"
    )  # pylint: disable=protected-access
    target = main._oracle_split_after_split(  # pylint: disable=protected-access  # under test
        split, base, 42, "toy", flag="--target_oracle_split"
    )
    assert all(np.array_equal(a, b) for a, b in zip(source(np.arange(40)), target(np.arange(40))))
