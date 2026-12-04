"""Tests for kv_memory.py on synthetic keys and values (CPU, no model), in FieldSpaceNN's local attention
layout: one query per cell against the keys of its window, the cell itself first."""

import math

import pytest
import torch
import torch.nn.functional as F
from fieldspacenn.src.modules.transformer.transformer_base import safe_scaled_dot_product_attention

from messe.reconstructor_forecaster.config import MemoryConfig
from messe.reconstructor_forecaster.kv_memory import KVMemory

HEADS, CELLS, CHANNELS = 2, 5, 4
# Each cell's window: itself, then its neighbours. Cell 4 misses one neighbour (repeated self, not searched).
WINDOW = torch.tensor([[0, 1, 2], [1, 0, 3], [2, 0, 4], [3, 1, 4], [4, 2, 4]])
W = WINDOW.shape[1]
T0, DT = 1.78e9, 600.0


def _local(seed, windows=1):
    """q (windows·cells, heads, 1, ch) and k, v (windows·cells, heads, W, ch)."""
    torch.manual_seed(seed)
    q = torch.randn(windows * CELLS, HEADS, 1, CHANNELS)
    k, v = (torch.randn(windows * CELLS, HEADS, W, CHANNELS) for _ in range(2))
    return q, k, v


def _entry(step):
    """Own-cell keys and values (heads, cells, ch) stored at ``step``."""
    torch.manual_seed(1000 + step)
    return torch.randn(HEADS, CELLS, CHANNELS), torch.randn(HEADS, CELLS, CHANNELS)


def _times(first_step, n_context=2):
    """Valid times of a window whose first context step is ``first_step``."""
    return [T0 + (first_step + j) * DT for j in range(n_context + 1)]


def _memory(size=100, span=1e9, topk=3, skip=0):
    """A memory of a fixed ``span`` seconds."""
    return KVMemory(WINDOW, HEADS, CHANNELS, size, skip, topk, initial_span=span, full_span=span, span_ramp=0)


def _filled(n_steps, **kwargs):
    """A memory with entries stamped at steps 0 .. n_steps - 1."""
    memory = _memory(**kwargs)
    for step in range(n_steps):
        memory.store(*_entry(step), T0 + step * DT)
    return memory


def _set(memory, gate=None, log_scale=None):
    with torch.no_grad():
        for parameter, value in ((memory.gate, gate), (memory.log_scale, log_scale)):
            parameter.copy_(parameter if value is None else value)


def test_of_turns_model_times_into_sample_steps():
    """The ring holds the whole span before the live window's context: n_context + span steps."""
    config = MemoryConfig(
        seconds=20 * DT + 1, skip_seconds=3 * DT, topk=4, gate_lr=1e-2, gate_lr_warmup_seconds=0.0,
        initial_seconds=2 * DT, span_warmup_seconds=6 * DT,
    )
    memory = KVMemory.of(config, 2, DT, WINDOW, HEADS, CHANNELS)
    assert memory.keys.shape == memory.values.shape == (22, HEADS, CELLS, CHANNELS)
    assert (memory.skip, memory.topk, memory.span_ramp) == (3, 4, 6)
    assert (memory.span, memory.initial_span, memory.full_span) == (2 * DT, 2 * DT, 20 * DT + 1)
    assert [name for name, _ in memory.named_parameters()] == ["gate", "log_scale"]
    assert memory.stats(CELLS) == {"gate": 0.5, "scale": pytest.approx(10.0), "age_h": 0.0, "span_h": 2 * DT / 3600}


def test_ring_keeps_the_last_steps_skips_the_first_and_stores_normalized_keys():
    memory = _filled(9, size=4, skip=2)
    assert memory.n_offered == 9
    stamps = sorted(((memory.seconds - T0) / DT).round().long().tolist())
    assert stamps == [5, 6, 7, 8]
    newest = torch.argmax(memory.seconds)
    k, v = _entry(8)
    assert torch.allclose(memory.keys[newest], F.normalize(k, dim=-1)) and torch.equal(memory.values[newest], v)
    assert memory.searched.tolist() == [[True] * 3] * 4 + [[True, True, False]]


def test_stored_entries_carry_no_gradient():
    memory = _memory()
    k, v = (t.requires_grad_() for t in _entry(0))
    memory.store(k, v, T0)
    assert not memory.keys.requires_grad and not memory.values.requires_grad


def test_without_visible_entries_the_output_is_the_local_attention_exactly():
    q, k, v = _local(50, windows=2)
    local = safe_scaled_dot_product_attention(q, k, v)
    out, age = _memory(10).read(q, k, v, _times(0))  # nothing stored
    assert torch.equal(out, local) and age is None
    out, age = _filled(3).read(q, k, v, _times(0))  # stamps 0-2: not before a window starting at step 0
    assert torch.equal(out, local) and age is None


def test_a_window_reads_only_stamps_within_the_span_before_its_first_context_step():
    """Entries stamped at the first context step or later, or older than the span, get no weight even
    with a perfect key; with one visible entry and topk 1 the memory output is that entry's value of
    the best-matching window cell."""
    q, k, v = _local(60)
    memory = _memory(10, span=3 * DT, topk=1)
    first = 10
    query = q[:, :, 0].transpose(0, 1)  # (heads, cells, ch)
    visible_value = torch.randn(HEADS, CELLS, CHANNELS)
    for step in (first - 4, first - 2, first, first + 1):  # too old, visible, own context, future
        value = visible_value if step == first - 2 else torch.full((HEADS, CELLS, CHANNELS), 1e3)
        memory.store(query, value, T0 + step * DT)  # each cell's key = its own query
    _set(memory, gate=torch.tensor([20.0, -20.0]))  # head 0 reads the memory only, head 1 not at all
    out, age = memory.read(q, k, v, _times(first))
    local = safe_scaled_dot_product_attention(q, k, v)
    assert torch.allclose(out[:, 0, 0], visible_value[0], atol=1e-6)  # cosine 1 with its own entry
    assert torch.allclose(out[:, 1], local[:, 1], atol=1e-6)
    hours_before_forecast = (_times(first)[-1] - (T0 + (first - 2) * DT)) / 3600
    assert torch.allclose(age, torch.full((HEADS, CELLS), hours_before_forecast))


@pytest.mark.parametrize("first", [20, 8])  # all 12 entries visible, or only stamps 0-7
def test_topk_attention_matches_a_brute_force_search_over_the_window(first):
    memory = _filled(12, topk=4)
    gate, log_scale = torch.tensor([0.3, -0.7]), torch.tensor([1.5, 2.5])
    _set(memory, gate, log_scale)
    q, k, v = _local(70)
    out, _ = memory.read(q, k, v, _times(first))
    local = safe_scaled_dot_product_attention(q, k, v)
    g = torch.sigmoid(gate)
    steps = [s for s in range(12) if T0 + s * DT < _times(first)[0]]
    for h in range(HEADS):
        for cell in range(CELLS):
            neighbours = [c for j, c in enumerate(WINDOW[cell].tolist()) if j == 0 or c != cell]
            keys = torch.stack([_entry(s)[0][h, c] for s in steps for c in neighbours])
            values = torch.stack([_entry(s)[1][h, c] for s in steps for c in neighbours])
            query = q[cell, h, 0]
            cosine = F.normalize(keys, dim=-1) @ F.normalize(query, dim=0)
            best = cosine.topk(4).indices
            expected = (log_scale[h].exp() * cosine[best]).softmax(0) @ values[best]
            mixed = g[h] * expected + (1 - g[h]) * local[cell, h, 0]
            assert torch.allclose(out[cell, h, 0], mixed, atol=1e-5), (h, cell)


def test_only_window_0_reads_the_memory():
    """Windows after the first (replayed ones) get the local attention exactly, whatever the memory holds."""
    q, k, v = _local(75, windows=3)
    out, age = _filled(12).read(q, k, v, _times(20))
    local = safe_scaled_dot_product_attention(q, k, v)
    assert torch.equal(out[CELLS:], local[CELLS:])
    assert not torch.allclose(out[:CELLS], local[:CELLS]) and age.shape == (HEADS, CELLS)


def test_each_cell_reads_only_the_entries_of_its_window():
    memory = _filled(6)
    q, k, v = _local(80)
    before, _ = memory.read(q, k, v, _times(10))
    memory.keys[:, :, 3] = F.normalize(torch.randn_like(memory.keys[:, :, 3]), dim=-1)  # cell 3's entries
    memory.values[:, :, 3] = torch.randn_like(memory.values[:, :, 3])
    after, _ = memory.read(q, k, v, _times(10))
    reach = [c for c in range(CELLS) if 3 in WINDOW[c].tolist()]  # cells 1 and 3
    assert reach == [1, 3]
    assert all(torch.equal(before[c], after[c]) for c in range(CELLS) if c not in reach)
    assert all(not torch.equal(before[c], after[c]) for c in reach)


def test_stored_key_scale_does_not_change_the_result():
    q, k, v = _local(85)
    outs = []
    for factor in (1.0, 50.0):
        memory = _memory()
        for step in range(6):
            key, value = _entry(step)
            memory.store(key * factor, value, T0 + step * DT)
        outs.append(memory.read(q, k, v, _times(10))[0])
    assert torch.allclose(*outs, atol=1e-6)


def test_gradients_reach_the_queries_gate_and_scale_but_not_the_stored_entries():
    memory = _filled(6)
    q, k, v = (t.requires_grad_() for t in _local(90))
    out, _ = memory.read(q, k, v, _times(10))
    out.square().sum().backward()
    assert q.grad.abs().sum() > 0 and memory.gate.grad.abs().sum() > 0 and memory.log_scale.grad.abs().sum() > 0
    assert memory.keys.grad is None and not memory.keys.requires_grad and not memory.values.requires_grad


@pytest.mark.parametrize("stored", [0, 3])
def test_without_visible_entries_the_gate_and_scale_still_get_a_zero_gradient(stored):
    """DDP (find_unused_parameters=False) needs a gradient for every parameter."""
    memory = _filled(stored)
    out, _ = memory.read(*_local(95), _times(0))
    out.sum().backward()
    assert torch.equal(memory.gate.grad, torch.zeros(HEADS)) and torch.equal(memory.log_scale.grad, torch.zeros(HEADS))


def test_a_training_pass_widens_the_span_reads_and_then_stores_window_0s_own_keys():
    """Span 2 steps at first, +1 step per pass that read the memory, up to 4. Each training pass stores the
    own-cell keys and values of window 0, stamped with its last context step; an eval pass only reads."""
    memory = KVMemory(WINDOW, HEADS, CHANNELS, size=10, skip=0, topk=3, initial_span=2 * DT, full_span=4 * DT, span_ramp=2)
    spans, n_reads = [], []
    for step in range(7):  # window `step`: context steps step, step + 1, forecast step + 2
        q, k, v = _local(step, windows=2)
        memory(q, k, v, [_times(step), _times(step + 50)])
        spans.append(memory.span / DT)
        n_reads.append(memory.n_reads)
        assert torch.equal(memory.values[step], v[:CELLS, :, 0].transpose(0, 1))
        assert torch.allclose(memory.keys[step], F.normalize(k[:CELLS, :, 0].transpose(0, 1), dim=-1))
        assert memory.seconds[step] == T0 + (step + 1) * DT
        if step == 2:  # the first read: the entry stamped at step 1, 3 steps before the forecast
            assert memory.stats(CELLS)["age_h"] == pytest.approx(3 * DT / 3600)
    assert spans == [2, 2, 2, 3, 4, 4, 4]
    assert n_reads == [0, 0, 1, 2, 3, 4, 5]
    memory.eval()
    out = memory(*_local(99), [_times(20)])
    assert (memory.n_offered, memory.n_reads, out.shape) == (7, 5, (CELLS, HEADS, 1, CHANNELS))


@pytest.mark.parametrize("n_steps", [1, 9])  # nothing stored yet (skip), and a ring that has wrapped
def test_stream_state_round_trip_keeps_entries_counters_and_the_next_slot(tmp_path, n_steps):
    before = _filled(n_steps, size=4, skip=1)
    before.n_reads = 3
    torch.save(before.stream_state_dict(), tmp_path / "memory.pt")
    after = _memory(size=4, skip=1)
    after.load_stream_state_dict(torch.load(tmp_path / "memory.pt", weights_only=True), torch.device("cpu"))
    for memory in (before, after):
        memory.store(*_entry(n_steps), T0 + n_steps * DT)
    for name in ("keys", "values", "seconds"):  # empty slots have NaN stamps
        torch.testing.assert_close(getattr(after, name), getattr(before, name), rtol=0, atol=0, equal_nan=True)
    assert (after.n_offered, after.n_reads, after.next) == (before.n_offered, before.n_reads, before.next)


def test_the_gates_start_half_open_and_the_score_scale_at_ten():
    stats = _memory().stats(n_owned=1)
    assert stats["gate"] == 0.5 and math.isclose(stats["scale"], 10.0, rel_tol=1e-6)
    assert stats["age_h"] == 0.0  # no read yet
