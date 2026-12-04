"""Tests for messe.common_utils.training: dry-run statistics, linear ramps, log averages, checkpoints and the
state files a run goes on from."""

import os

import pytest
import torch
from thread_comm import run_ranks

from messe.common_utils.training import RunningMeanStd, StateFiles, linear_ramp, mean_stats, save_checkpoint


def test_running_mean_std_matches_torch_moments_and_normalizes():
    torch.manual_seed(0)
    samples = torch.randn(50, 6, 3) * 2.0 + 5.0
    stats = RunningMeanStd(n_samples=50)
    for i, sample in enumerate(samples):
        assert stats.update(sample) == (i == 49)
    torch.testing.assert_close(stats.mean, samples.mean(dim=0), atol=1e-4, rtol=0)
    torch.testing.assert_close(stats.std, samples.std(dim=0, unbiased=False), atol=1e-4, rtol=0)
    torch.testing.assert_close(stats.normalize(samples[0]), (samples[0] - stats.mean) / stats.std)


def test_running_mean_std_is_fixed_after_n_samples():
    stats = RunningMeanStd(n_samples=3)
    for value in (1.0, 2.0):
        assert not stats.update(torch.full((2,), value))
    assert stats.update(torch.full((2,), 3.0))
    assert stats.update(torch.tensor([1000.0, -1000.0]))
    assert torch.equal(stats.mean, torch.full((2,), 2.0)) and stats.count == 3


def test_mean_stats_averages_numbers_and_per_level_dicts():
    rows = [{"recon": {4: 1.0, 8: 3.0}, "fc_rmse": 2.0}, {"recon": {4: 3.0, 8: 5.0}, "fc_rmse": 4.0}]
    assert mean_stats(rows) == {"recon": {4: 2.0, 8: 4.0}, "fc_rmse": 3.0}


def test_save_checkpoint_replaces_the_file_and_loads_without_pickled_code(tmp_path):
    path = str(tmp_path / "saved_models" / "model.pt")
    for step in (1, 2):
        save_checkpoint(path, {"step": step, "forcings": ["sic"], "mean": torch.ones(3)})
    loaded = torch.load(path, weights_only=True)
    assert loaded["step"] == 2 and loaded["forcings"] == ["sic"] and not (tmp_path / "saved_models" / "model.pt.tmp").exists()


def test_running_mean_std_state_round_trip_mid_dry_run_and_after(tmp_path):
    whole, before = RunningMeanStd(n_samples=4), RunningMeanStd(n_samples=4)
    for value in (1.0, 2.0):
        whole.update(torch.full((2,), value))
        before.update(torch.full((2,), value))
    save_checkpoint(str(tmp_path / "s.pt"), before.state_dict())
    after = RunningMeanStd(n_samples=4)
    after.load_state_dict(torch.load(tmp_path / "s.pt", weights_only=True))
    for value in (3.0, 6.0):
        assert whole.update(torch.full((2,), value)) == after.update(torch.full((2,), value))
    assert torch.equal(whole.mean, after.mean) and torch.equal(whole.std, after.std)


@pytest.mark.parametrize(
    "count, start, length, expected",
    [(0, 0, 4, 0.0), (1, 0, 4, 0.25), (4, 0, 4, 1.0), (9, 0, 4, 1.0), (3, 5, 2, 0.0), (6, 5, 2, 0.5), (0, 0, 0, 0.0), (1, 0, 0, 1.0)],
)
def test_linear_ramp_is_zero_until_start_then_linear_up_to_one(count, start, length, expected):
    assert linear_ramp(count, start, length) == expected


def test_state_files_keep_every_shared_state_and_each_ranks_newest_own_ones(tmp_path):
    stamps = ["20200101T000000", "20200201T000000", "20200301T000000"]

    def rank_fn(comm):
        states = StateFiles(str(tmp_path), "rf", comm)
        for i, stamp in enumerate(stamps):
            states.save(stamp, {"step": i}, {"rank": comm.Get_rank(), "step": i})
        return states.load(stamps[-1], torch.device("cpu"))

    loaded = run_ranks(2, rank_fn)
    assert [own for _, own in loaded] == [{"rank": 0, "step": 2}, {"rank": 1, "step": 2}]
    assert all(shared == {"step": 2} for shared, _ in loaded)
    own = sorted(name for name in os.listdir(tmp_path) if "_rank" in name)
    assert own == [f"rf_{stamp}_rank{rank:03d}.pt" for stamp in stamps[1:] for rank in (0, 1)]
    assert sorted(name for name in os.listdir(tmp_path) if "_rank" not in name) == [f"rf_{stamp}.pt" for stamp in stamps]
