import pytest

from xengine_worker.dsv41_kv import ArenaCost, available_bytes

COST = ArenaCost((3 * 64 + 128) * (512 + 128) * 2, 43 * 128 * 512 * 2, 3 * 64 * 8 * 512 * 2)


def plan(budget, cap=1536, auto=True):
    return COST.plan(
        budget, context=1024, ceiling=10240, swa_cap=cap, auto_swa=auto, slots=8, step=2048
    )


def test_memory_budget_accounts_for_existing_allocations_and_reserve():
    gib = 1 << 30
    assert available_bytes(8 * gib, 32 * gib, 0.875) == 3 * gib
    assert available_bytes(3 * gib, 32 * gib, 0.875) < 0
    with pytest.raises(ValueError):
        available_bytes(gib, 32 * gib, float("nan"))


@pytest.mark.parametrize(
    ("cap", "auto", "floor"), [(1536, True, 41), (96, False, 96), (0, False, 0)]
)
def test_capacity_bounds_and_monotonicity(cap, auto, floor):
    minimum = COST.size(1024, floor)
    with pytest.raises(ValueError, match="insufficient DeepSeek"):
        plan(minimum - 1, cap, auto)
    previous = plan(minimum, cap, auto)
    assert previous == (1024, floor)
    for budget in range(minimum, COST.size(10240, cap), 7 << 20):
        pages, swa = plan(budget, cap, auto)
        assert previous[0] <= pages <= 10240
        assert previous[1] <= swa <= cap
        assert COST.size(pages, swa) <= budget
        previous = pages, swa
    assert plan(COST.size(10240, cap) + 1, cap, auto) == (10240, cap)


def test_fixed_swa_must_fit_including_boundary_chunk():
    with pytest.raises(ValueError):
        plan(16 << 30, 40, False)
    with pytest.raises(ValueError):
        plan(COST.size(1024, 95), 96, False)


def test_1214_measured_budget_and_fixed_profile():
    budget = 157302784 + (1 << 30)
    assert COST.size(1024, 41) == 664174592
    pages, swa = plan(budget)
    assert pages >= 1024
    assert swa - 3 * 8 >= 1 + 8 * ((131 + 512 + 127) // 128)
    fixed_pages, fixed_swa = plan(budget, 96, False)
    assert fixed_pages >= 1024 and fixed_swa == 96
    assert COST.size(fixed_pages, fixed_swa) <= budget < COST.size(fixed_pages + 1, fixed_swa)
