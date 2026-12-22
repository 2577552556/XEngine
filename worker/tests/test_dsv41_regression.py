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


def test_repeat_verifies_concurrency_cache_and_output_stability():
    def verify():
        return BENCH["verify"](batches, lookup_only=False, dspark=False, repeat=True)

    batches = []
    for c in BENCH["REPEATS"]:
        rows = [
            dict(
                prompt_sha="prompt",
                output_sha="response",
                usage=dict(
                    prompt_tokens=1012,
                    completion_tokens=96,
                    prompt_tokens_details=dict(cached_tokens=0),
                ),
            )
            for _ in range(c)
        ]
        metrics = dict(num_preemptions_total=0)
        batches.append(
            dict(kind="repeat", k=1, c=c, peak=c, rows=rows, before=metrics, after=metrics)
        )
    assert verify()["matched"] == 31
    batch = batches[4]
    batch["peak"] = 4
    with pytest.raises(ValueError, match="concurrency"):
        verify()
    batch["peak"] = 8
    row = batch["rows"][0]
    details = row["usage"]["prompt_tokens_details"]
    details["cached_tokens"] = 128
    with pytest.raises(ValueError, match="prefix caching"):
        verify()
    details["cached_tokens"] = 0
    row["prompt_sha"] = "different"
    with pytest.raises(ValueError, match="different repeat prompts"):
        verify()
    row["prompt_sha"] = "prompt"
    row["output_sha"] = BENCH["digest"]("")
    with pytest.raises(ValueError, match="missing repeat"):
        verify()
    row["output_sha"] = "another"
    with pytest.raises(ValueError, match="unstable output multiset"):
        verify()
    batches[5]["rows"][-1]["output_sha"] = "another"
    with pytest.raises(ValueError, match="cross-batch divergence at c=8"):
        verify()


def test_speculation_stats_distinguish_parallel_steps_and_idle_runs():
    stats = BENCH["speculation_stats"]
    before = dict(spec_decode_num_drafts_total=2, spec_decode_num_accepted_tokens_total=3)
    after = dict(spec_decode_num_drafts_total=6, spec_decode_num_accepted_tokens_total=10)
    rows = [dict(first=1, end=1.25)]
    assert stats({}, {}, rows) == stats(before, before, rows) == {}
    assert stats(before, after, rows) == dict(
        verify_steps=4, accepted_per_verify=1.75, wall_ms_per_verify=62.5
    )
    assert "wall_ms_per_verify" not in stats(before, after, rows * 2)
    with pytest.raises(ValueError, match="verification counter reset"):
        stats(after, before, rows)


def test_short_detects_drift_in_a_single_packed_prompt():
    batches = []
    for prompts in BENCH["short_batches"]():
        rows = [
            dict(
                prompt_sha=BENCH["digest"](p),
                output_sha=BENCH["digest"]("answer " + p),
                usage=dict(completion_tokens=192, prompt_tokens_details=dict(cached_tokens=0)),
            )
            for p in prompts
        ]
        batches.append(dict(rows=rows, c=len(rows), peak=len(rows)))
    assert BENCH["check_short"](batches)["matched"] == 32
    batches[-1]["rows"][3]["output_sha"] = "changed"
    with pytest.raises(ValueError, match="short prompt divergence at c=8"):
        BENCH["check_short"](batches)
