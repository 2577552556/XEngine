import runpy
from pathlib import Path

import pytest

BENCH = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/dsv41_regression.py"))


def test_retrieval_detects_wrong_answers_and_short_inputs():
    rows = [
        dict(index=i, answer=answer, usage=dict(prompt_tokens=122800))
        for i, answer in enumerate(BENCH["CODES"])
    ]
    check = BENCH["check_lookup"]
    check(rows)
    for invalid in (rows[:-1], rows[::-1], rows + rows):
        with pytest.raises(ValueError):
            check(invalid)
    rows[-1]["answer"] = rows[0]["answer"]
    with pytest.raises(ValueError):
        check(rows)
    rows[-1]["answer"] = BENCH["CODES"][-1]
    rows[-1]["usage"]["prompt_tokens"] = 4200
    with pytest.raises(ValueError):
        check(rows)


def test_regression_rejects_partial_logs():
    with pytest.raises(ValueError, match="missing"):
        BENCH["verify"]([], lookup_only=False, dspark=True)


def test_lookup_requires_actual_speculation_and_no_preemption():
    before = dict(
        num_preemptions_total=0,
        spec_decode_num_draft_tokens_total=0,
        spec_decode_num_accepted_tokens_total=0,
    )
    batches = [dict(kind="warmup", k=0, c=1, rows=[{}])]
    index = 0
    for size in (1, 2, 4, 8, 2):
        rows = [
            dict(index=i, answer=BENCH["CODES"][i], usage=dict(prompt_tokens=122800))
            for i in range(index, index + size)
        ]
        after = dict(before)
        after["spec_decode_num_draft_tokens_total"] += 5 * size
        after["spec_decode_num_accepted_tokens_total"] += size
        batches.append(dict(kind="lookup", k=120, c=size, rows=rows, before=before, after=after))
        before = after
        index += size
    verify = BENCH["verify"]
    assert verify(batches, lookup_only=True, dspark=True)["lookups"] == 17
    with pytest.raises(ValueError, match="unexpected speculative"):
        verify(batches, lookup_only=True, dspark=False)
    batches[-1]["after"]["num_preemptions_total"] = 1
    with pytest.raises(ValueError, match="preemption"):
        verify(batches, lookup_only=True, dspark=True)
    batches[-1]["after"] = batches[-1]["before"]
    with pytest.raises(ValueError, match="no accepted"):
        verify(batches, lookup_only=True, dspark=True)

    for batch in batches[1:]:
        batch["before"] = batch["after"] = dict(num_preemptions_total=0)
    assert verify(batches, lookup_only=True, dspark=False)["lookups"] == 17
    with pytest.raises(ValueError, match="unexpected speculative"):
        verify(batches, lookup_only=True, dspark=True)
