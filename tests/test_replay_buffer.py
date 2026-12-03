"""Tests for reconstructor_forecaster/replay_buffer.py: steps stored once, windows assembled when drawn."""

import torch

from messe.reconstructor_forecaster.latent_replay import ReplayBuffer

T0, DT = 1.78e9, 600.0


def _step(k):
    """Latent and forcings of sample step k: the latent holds k, the forcings -k."""
    return ({0: torch.full((1, 1, 1, 1, 1, 1), float(k))},
            {0: torch.full((1, 1, 1, 1), -float(k))})


def test_replay_buffer_stores_each_step_once_and_draws_windows_without_replacement():
    buffer = ReplayBuffer(n_context=2, size=3, batch=2, generator=torch.Generator().manual_seed(0))
    assert not buffer.context_full and buffer.sample() == []
    for k in range(8):
        buffer.append(T0 + k * DT, *_step(k))
    assert [s for s, _, _ in buffer.steps] == [T0 + k * DT for k in range(3, 8)]  # n_context + size steps
    context, forcings, seconds = buffer.context()
    assert context[0].flatten().tolist() == [6, 7] and seconds == [T0 + 6 * DT, T0 + 7 * DT]
    assert forcings[0].flatten().tolist() == [-6, -7]
    for _ in range(20):
        drawn = buffer.sample()
        targets = [int(w.target[0].item()) for w in drawn]
        assert len(targets) == len(set(targets)) == 2 and set(targets) <= {5, 6, 7}
        for w, k in zip(drawn, targets):
            assert w.context[0].flatten().tolist() == [k - 2, k - 1]
            assert w.forcings[0].flatten().tolist() == [2 - k, 1 - k, -k]  # context steps, then the target's
            assert w.seconds == [T0 + j * DT for j in (k - 2, k - 1, k)]
    small = ReplayBuffer(n_context=2, size=3, batch=2, generator=torch.Generator().manual_seed(0))
    for k in range(3):
        small.append(T0 + k * DT, *_step(k))
    assert [int(w.target[0].item()) for w in small.sample()] == [2]


def test_replay_buffer_never_draws_windows_touching_the_skipped_steps():
    """With skip=3, steps 0-2 never appear in a drawn window, also after
    the deque has pushed old steps out."""
    buffer = ReplayBuffer(n_context=2, size=6, batch=10, generator=torch.Generator().manual_seed(0), skip=3)

    def drawn_targets():
        return sorted(int(w.target[0].item()) for w in buffer.sample())

    for k in range(5):
        buffer.append(T0 + k * DT, *_step(k))
    assert drawn_targets() == []  # every stored window still has skipped steps in its context
    buffer.append(T0 + 5 * DT, *_step(5))
    assert drawn_targets() == [5]  # context 3, 4
    for k in range(6, 12):
        buffer.append(T0 + k * DT, *_step(k))
    assert [int(lv[0].item()) for _, lv, _ in buffer.steps] == list(range(4, 12))
    assert drawn_targets() == list(range(6, 12))  # target 5 lost its context step 3


def test_replay_off_draws_no_random_numbers():
    rng = torch.Generator().manual_seed(0)
    state = rng.get_state()
    buffer = ReplayBuffer(n_context=2, size=0, batch=10, generator=rng)
    for k in range(5):
        buffer.append(T0 + k * DT, *_step(k))
    assert len(buffer.steps) == 2 and buffer.context_full
    assert buffer.sample() == [] and torch.equal(rng.get_state(), state)


def test_replay_buffer_state_round_trip_draws_the_same_windows(tmp_path):
    """Stored steps, counters (the skip) and the random draws go on after a weights-only reload."""
    def filled():
        buffer = ReplayBuffer(n_context=2, size=4, batch=2, generator=torch.Generator().manual_seed(0), skip=1)
        for k in range(7):
            buffer.append(T0 + k * DT, *_step(k))
        return buffer

    whole, before = filled(), filled()
    torch.save(before.state_dict(), tmp_path / "replay.pt")
    after = ReplayBuffer(n_context=2, size=4, batch=2, generator=torch.Generator().manual_seed(99), skip=1)
    after.load_state_dict(torch.load(tmp_path / "replay.pt", weights_only=True), torch.device("cpu"))
    assert after.n_appended == 7 and len(after.steps) == 6
    for k in range(7, 10):
        for buffer in (whole, after):
            buffer.append(T0 + k * DT, *_step(k))
        drawn = [buffer.sample() for buffer in (whole, after)]
        assert [w.seconds for w in drawn[0]] == [w.seconds for w in drawn[1]]
        assert all(torch.equal(a.target[0], b.target[0]) for a, b in zip(*drawn, strict=True))
