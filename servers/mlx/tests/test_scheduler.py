from dataclasses import replace
from unittest.mock import Mock

import torch
from zonos3_mlx.scheduler import Job, _Active


def test_remove_later_active_job_without_comparing_tensors():
    first = _Active(Mock(spec=Job), [], [], torch.Generator(), torch.zeros(2), False, 1)
    second = replace(first, history=first.history.clone())
    active = [first, second]

    active.remove(second)

    assert len(active) == 1
    assert active[0] is first
