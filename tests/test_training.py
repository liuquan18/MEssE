"""Tests for messe.common_utils.training: dry-run statistics, log averages, checkpoints."""

import torch

from messe.common_utils.training import RunningMeanStd, mean_stats, save_checkpoint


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
