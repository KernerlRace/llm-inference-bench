from llm_bench.slots import batches, is_contiguous, summarize


def _line(slot: int, ms: float, tokens: int = 256) -> str:
    return f"slot print_timing: id  {slot} | task {slot + 10} |        eval time =    {ms:.2f} ms /   {tokens} tokens\n"


LOG = (
    _line(0, 900.0, 32)  # warm-up, too short to count
    + _line(2, 2100.0)
    + _line(3, 2101.0)  # an adjacent pair, fast
    + _line(0, 6500.0)
    + _line(7, 6502.0)  # a gapped pair, slow
    + _line(0, 3100.0)
    + _line(1, 3101.0)
    + _line(0, 3102.0)  # same time but a repeated slot: next batch starts
)


def test_batches_split_on_time_and_repeated_slot():
    found = batches(LOG)
    assert [b["slots"] for b in found] == [[2, 3], [0, 7], [0, 1], [0]]
    assert found[0]["contiguous"] and not found[1]["contiguous"]
    assert round(found[1]["ms_per_token"], 1) == 25.4


def test_summary_groups_by_stream_count_and_layout():
    s = summarize(batches(LOG))
    assert s[(2, True)]["n"] == 2 and s[(2, False)]["n"] == 1
    assert is_contiguous([4]) and not is_contiguous([1, 3])
