"""cnn_check.py pieces that need no dataset: the --chunk target and the network's output width."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")     # requirements-cnn.txt; CI installs requirements.txt only

from cnn_check import H, W, Net, chunk_actions, null_verdict  # noqa: E402


def test_chunk_of_one_is_the_action_itself():
    a = np.arange(12, dtype=float).reshape(4, 3)
    assert np.array_equal(chunk_actions(a, 1), a)


def test_chunk_rows_hold_the_next_k_actions_and_repeat_the_last():
    a = np.arange(10, dtype=float).reshape(5, 2)          # action t = [2t, 2t + 1]
    c = chunk_actions(a, 3)
    assert c.shape == (5, 6)
    assert c[0].tolist() == [0, 1, 2, 3, 4, 5]            # t = 0: actions 0, 1, 2
    assert c[3].tolist() == [6, 7, 8, 9, 8, 9]            # t = 3: actions 3, 4, then 4 again
    assert c[4].tolist() == [8, 9] * 3                    # last frame: the last action K times
    assert np.array_equal(c[:, :2], a)                    # first block is the single-step target the score uses


def test_chunk_longer_than_the_episode():
    a = np.arange(4, dtype=float).reshape(2, 2)
    assert chunk_actions(a, 5).tolist() == [[0, 1] + [2, 3] * 4, [2, 3] * 5]


def test_net_output_width_follows_the_chunk():
    torch.manual_seed(0)
    im, st = torch.zeros(2, 3, H, W), torch.zeros(2, 12)
    assert Net(12, 6)(im, st).shape == (2, 6)
    assert Net(12, 6 * 4)(im, st).shape == (2, 24)


def test_null_is_undefined_with_one_seed():
    import json
    assert null_verdict(-0.0152, 0.0, 0.0, 1) is None           # one seed: std 0, "inside 2 std" could never hold
    assert json.dumps({"null": null_verdict(0.0, 0.0, 0.0, 1)}) == '{"null": null}'
    assert null_verdict(0.0048, 0.0069, 0.0077, 3) is True      # the published 3-seed row
    assert null_verdict(0.0300, 0.0069, 0.0077, 3) is False
    assert null_verdict(-0.0150, 0.0050, 0.0100, 3) is True      # the limit is 2 std of the larger one
