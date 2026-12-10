"""Command-line entry points."""

import pytest

from rce import main


def test_help_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as exc:
        main.cli(["--help"])
    assert exc.value.code == 0
    assert "--loss_modes" in capsys.readouterr().out


def test_list_configs_prints_every_section(capsys):
    with pytest.raises(SystemExit) as exc:
        main.cli(["--list_configs"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "R2c_orig" in out and "advanced.yaml" in out


def test_explicit_flags_are_tracked():
    parser = main.build_parser()
    args, explicit = main.parse_with_explicit(parser, ["--epochs", "3", "--loss_modes", "R1"])
    assert args.epochs == 3
    assert {"epochs", "loss_modes"} <= explicit
    assert "batch_size" not in explicit


def test_source_subjects_and_target_modalities_parse():
    parser = main.build_parser()
    args, explicit = main.parse_with_explicit(
        parser,
        ["--source_subjects", "ids.npy", "--modalities", "abp", "--target_modalities", "ppg"],
    )
    assert args.source_subjects == "ids.npy"
    assert args.modalities == ["abp"] and args.target_modalities == ["ppg"]
    assert {"source_subjects", "target_modalities"} <= explicit
    defaults, _ = main.parse_with_explicit(parser, [])
    assert defaults.source_subjects is None and defaults.target_modalities is None
