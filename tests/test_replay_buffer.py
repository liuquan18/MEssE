"""Tests for reconstructor_forecaster/latent_replay.py: whole chunks of n_context + 1 steps, kept back to back
or spread evenly over a span that grows, drawn at random."""

import numpy as np
import torch

from messe.reconstructor_forecaster.config import ReplayConfig
from messe.reconstructor_forecaster.latent_replay import ReplayBuffer

T0, DT = 1.78e9, 600.0


def _step(k):
    """Latent and forcings of sample step k: the latent holds k, the forcings -k."""
    return ({0: torch.full((1, 1, 1, 1, 1, 1), float(k))},
            {0: torch.full((1, 1, 1, 1), -float(k))})


def _fill(buffer, steps):
    for k in steps:
        buffer.append(T0 + k * DT, *_step(k))


def _targets(windows):
    return [int(w.target[0].item()) for w in windows]


def _buffer(size, batch=2, skip=0, final_span=None, span_start=0, span_ramp=0, seed=0):
    """A buffer of n_context 2, so chunks of 3 steps; without growth unless ``final_span`` is given."""
    final_span = size if final_span is None else final_span
    generator = torch.Generator().manual_seed(seed)
    return ReplayBuffer(2, size, batch, generator, skip=skip, final_span=final_span, span_start=span_start, span_ramp=span_ramp)


def test_of_turns_model_times_into_sample_steps():
    config = ReplayConfig(
        seconds=10 * DT + 1, skip_seconds=2 * DT, batch=3, span_seconds=30 * DT + 1, span_start_seconds=5 * DT,
        span_warmup_seconds=20 * DT,
    )
    buffer = ReplayBuffer.of(config, 2, DT, torch.Generator())
    assert (buffer.n_context, buffer.size, buffer.batch, buffer.skip) == (2, 10, 3, 2)
    assert (buffer.final_span, buffer.span_start, buffer.span_ramp) == (30, 5, 20)


def test_a_window_is_the_live_context_then_the_given_step():
    buffer = _buffer(9)
    _fill(buffer, range(5))
    latent, forcings = _step(5)
    window = buffer.window(latent, forcings, T0 + 5 * DT)
    assert window.context[0].flatten().tolist() == [3, 4] and window.target is latent
    assert window.forcings[0].flatten().tolist() == [-3, -4, -5]  # context steps, then the target's
    assert window.seconds == [T0 + k * DT for k in (3, 4, 5)]


def test_a_drawn_window_is_one_whole_chunk():
    buffer = _buffer(9)
    assert not buffer.context_full and buffer.sample() == []
    _fill(buffer, range(11))
    assert list(buffer.chunks) == [0, 1, 2]  # steps 0-2, 3-5, 6-8: targets 2, 5, 8
    context, forcings, seconds = buffer.context()
    assert context[0].flatten().tolist() == [9, 10] and seconds == [T0 + 9 * DT, T0 + 10 * DT]
    assert forcings[0].flatten().tolist() == [-9, -10]
    assert buffer.latest[0] == T0 + 10 * DT
    for _ in range(20):
        drawn = buffer.sample()
        targets = _targets(drawn)
        assert len(targets) == len(set(targets)) == 2 and set(targets) <= {2, 5, 8}
        for w, k in zip(drawn, targets):
            assert w.context[0].flatten().tolist() == [k - 2, k - 1]
            assert w.forcings[0].flatten().tolist() == [2 - k, 1 - k, -k]  # context steps, then the target's
            assert w.seconds == [T0 + j * DT for j in (k - 2, k - 1, k)]
    buffer.append(T0 + 11 * DT, *_step(11))
    assert list(buffer.chunks) == [1, 2, 3]  # target 2 left the last 9 steps


def test_without_growth_the_chunks_are_back_to_back_over_the_last_size_steps():
    buffer = _buffer(12)
    for k in range(60):
        buffer.append(T0 + k * DT, *_step(k))
        targets = [3 * c + 2 for c in buffer.chunks]
        assert targets == [t for t in range(max(0, k + 1 - 12), k + 1) if t % 3 == 2]
        assert 3 * len(buffer.chunks) <= 12  # as many latents as 12 steps, besides the live context


def test_a_growing_span_keeps_the_number_of_chunks_and_spreads_them_out():
    """Span 30 steps (10 chunks back to back) until step 60, then growing linearly to 90 by step 120."""
    buffer = _buffer(30, final_span=90, span_start=60, span_ramp=60)
    for k in range(240):
        before = set(buffer.chunks)
        buffer.append(T0 + k * DT, *_step(k))
        assert set(buffer.chunks) - before <= {k // 3}  # only the chunk just completed can be added
        if k >= 30:
            assert len(buffer.chunks) in (9, 10, 11), k
        if k == 59:
            assert np.diff(list(buffer.chunks)).tolist() == [1] * 9  # back to back
    assert buffer.span() == 90
    chunks = list(buffer.chunks)
    first_target = 3 * chunks[0] + 2
    assert 240 - 90 <= first_target < 240 - 90 + 15  # the chunks reach back over the whole span
    gaps = np.diff(chunks)
    assert gaps.min() >= 2 and gaps.max() <= 5 and abs(gaps.mean() - 3) < 0.5  # spread evenly, one in three


def test_no_chunk_touches_the_skipped_steps():
    buffer = _buffer(30, batch=10, skip=4)
    _fill(buffer, range(9))
    assert list(buffer.chunks) == [2]  # chunk 1 (steps 3-5) starts before step 4
    assert _targets(buffer.sample()) == [8]


def test_an_empty_buffer_draws_no_random_numbers():
    buffer = _buffer(0, batch=10)
    state = buffer._rng.get_state()
    _fill(buffer, range(7))
    assert len(buffer.live) == 2 and buffer.context_full and not buffer.chunks
    assert buffer.sample() == [] and torch.equal(buffer._rng.get_state(), state)


def test_replay_buffer_state_round_trip_in_the_span_ramp_draws_the_same_chunks(tmp_path):
    """Live context, chunks, counters (skip and span) and the random draws go on after a weights-only reload."""
    kwargs = {"skip": 1, "final_span": 24, "span_start": 10, "span_ramp": 12}

    def filled():
        buffer = _buffer(12, **kwargs)
        _fill(buffer, range(16))
        return buffer

    whole, before = filled(), filled()
    torch.save(before.state_dict(), tmp_path / "replay.pt")
    after = _buffer(12, seed=99, **kwargs)
    after.load_state_dict(torch.load(tmp_path / "replay.pt", weights_only=True), torch.device("cpu"))
    assert after.n_appended == 16 and list(after.chunks) == list(whole.chunks) and len(after.chunks) >= 2
    for k in range(16, 40):
        for buffer in (whole, after):
            buffer.append(T0 + k * DT, *_step(k))
        drawn = [buffer.sample() for buffer in (whole, after)]
        assert [w.seconds for w in drawn[0]] == [w.seconds for w in drawn[1]]
        assert all(torch.equal(a.context[0], b.context[0]) for a, b in zip(*drawn, strict=True))
        assert list(after.chunks) == list(whole.chunks)
        assert torch.equal(after.context()[0][0], whole.context()[0][0])
