import unittest

from assay.spans import (
    InjectedBlock,
    SpanBounds,
    find_injected_block,
    find_segment_closer,
    label_count,
    resolve_spans,
)

MARKER = [1, 2]  # the turn opener, then the assistant role
USER_TURN = [1, 3, 4, 9]
SPECIAL = {1, 5, 7, 8, 9}


class SpansTest(unittest.TestCase):
    """The port of Halo's span search, on token lists written by hand."""

    def test_a_tool_reply_inside_the_model_turn_never_trains_and_the_answer_after_it_does(self):
        # Gemma 4: call 6, stop 7 (a terminator), reply 10, reply closer 8, answer 11, end of turn 9.
        round_ = [*USER_TURN, 1, 2, 6, 7, 10, 8, 11, 9]
        other = [*USER_TURN, 1, 2, 6, 7, 10, 8, 12, 9]
        eos = frozenset({7, 9})
        block = find_injected_block(round_, other, MARKER, eos, SPECIAL)
        self.assertEqual(block, InjectedBlock(opener=7, head=None, closer=8))
        spans = resolve_spans(round_, MARKER, eos, SpanBounds(turn_opener=1, injected_block=block))
        self.assertEqual(spans, [(4, 7), (10, 11)])
        self.assertEqual(label_count(spans), 6)

    def test_a_turn_written_in_segments_trains_whole(self):
        # Muse Glimmer: reasoning 6 closed by 5, which ends no turn, then the answer 7 and the end of turn 9.
        turn = [*USER_TURN, 1, 2, 6, 5, 1, 2, 7, 9]
        eos = frozenset({9})
        closer = find_segment_closer(turn, MARKER, eos, SPECIAL)
        self.assertEqual(closer, 5)
        self.assertEqual(resolve_spans(turn, MARKER, eos, SpanBounds(turn_opener=1, segment_closer=closer)), [(4, 11)])
        self.assertEqual(label_count(resolve_spans(turn, MARKER, eos, SpanBounds(turn_opener=1))), 4)

    def test_a_turn_without_its_own_terminator_borrows_none(self):
        # An earlier answer closed by 5, outside the terminators, then a user turn and a final answer.
        rows = [*USER_TURN, 1, 2, 6, 5, *USER_TURN, 1, 2, 7, 9]
        spans = resolve_spans(rows, MARKER, frozenset({9}), SpanBounds(turn_opener=1))
        self.assertEqual(spans, [(4, -1), (12, 15)])
        self.assertEqual(
            resolve_spans(rows, MARKER, frozenset({9}), SpanBounds(turn_opener=1), last_only=True), [(12, 15)]
        )


if __name__ == "__main__":
    unittest.main()
