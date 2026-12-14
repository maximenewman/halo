"""Which tokens of a rendered row carry loss, found as Halo's completion-only collators find them: each span runs from
the assistant marker to its turn's first terminator, bounded by the next marker and by another role's turn, restarts
after a block the template writes into the model's own turn, and runs on through a turn written in segments.

A port over plain token lists of `halo/data/completion_spans.py` (the padded and packed span policies), so the
analyzer counts labels without importing Halo or torch."""

from dataclasses import dataclass


@dataclass(frozen=True)
class InjectedBlock:
    """Blocks the template writes into the model's turn after the stop `opener` (Gemma 4's tool replies), each closing
    at `closer`; another may open at the opener or at `head`."""

    opener: int
    head: int | None
    closer: int


@dataclass(frozen=True)
class SpanBounds:
    turn_opener: int | None = None
    injected_block: InjectedBlock | None = None
    segment_closer: int | None = None


def find_markers(sequence: list[int], marker: list[int]) -> list[int]:
    m = len(marker)
    return [i for i, token in enumerate(sequence) if token == marker[0] and sequence[i : i + m] == marker]


def _first_terminator(sequence: list[int], start: int, stop: int, eos: frozenset[int], missing: int) -> int:
    return next((k for k in range(start, stop) if sequence[k] in eos), missing)


def _next_turn(sequence: list[int], start: int, stop: int, opener: int | None, marker: list[int]) -> int:
    if opener is None:
        return stop
    m = len(marker)
    return next((k for k in range(start, stop) if sequence[k] == opener and sequence[k : k + m] != marker), stop)


def _resume_position(sequence: list[int], stop: int, block: InjectedBlock, upper: int, eos: frozenset[int]):
    position = stop
    while position < upper and sequence[position] in (block.opener, block.head):
        limit = _first_terminator(sequence, position + 1, upper, eos, upper)
        closer = next((k for k in range(position + 1, limit) if sequence[k] == block.closer), None)
        if closer is None:
            return None
        position = closer + 1
    return position if position < upper else None


def _resumed_spans(sequence, stop, upper, eos, block, missing) -> list[tuple[int, int]]:
    spans = []
    while block is not None and stop != -1 and sequence[stop] == block.opener:
        resume = _resume_position(sequence, stop, block, upper, eos)
        if resume is None:
            break
        stop = _first_terminator(sequence, resume, upper, eos, missing)
        spans.append((resume, stop))
    return spans


def _opens_a_message(sequence: list[int], marker: int, eos: frozenset[int], closer: int | None) -> bool:
    return marker == 0 or sequence[marker - 1] in eos or sequence[marker - 1] == closer


def _continues_at_next_marker(sequence, content_start, end, upper, next_start, closer) -> bool:
    return (
        end == -1
        and closer is not None
        and upper == next_start < len(sequence)
        and upper - 1 >= content_start
        and sequence[upper - 1] == closer
        and closer not in sequence[content_start : upper - 1]
    )


def resolve_spans(
    sequence: list[int],
    marker: list[int],
    eos: frozenset[int],
    bounds: SpanBounds = SpanBounds(),
    *,
    last_only: bool = False,
    eos_fallback_to_end: bool = False,
) -> list[tuple[int, int]]:
    """`(start, end)` per span, the marker included and `end` the inclusive terminator, or -1 for a turn with none in
    its bounds, which trains nothing. `eos_fallback_to_end` is the packed policy: a row with no terminator at all ends
    its spans at the last position."""
    m = len(marker)
    starts = find_markers(sequence, marker)
    next_starts = [*starts[1:], len(sequence)]
    uppers = [
        _next_turn(sequence, s + m, n, bounds.turn_opener, marker) for s, n in zip(starts, next_starts, strict=True)
    ]
    terminators = [k for k, token in enumerate(sequence) if token in eos]
    if eos_fallback_to_end and starts and not terminators:
        terminators = [len(sequence) - 1]
    spans: list[tuple[int, int]] = []
    continues = False
    for start, upper, next_start in zip(starts, uppers, next_starts, strict=True):
        end = next((k for k in terminators if k > start), upper)
        end = end if end < upper else -1
        found = [(start, end), *_resumed_spans(sequence, end, upper, eos, bounds.injected_block, -1)]
        if continues:
            spans[-1] = (spans[-1][0], end)
            found = found[1:]
        spans.extend(found)
        continues = _opens_a_message(sequence, start, eos, bounds.segment_closer) and _continues_at_next_marker(
            sequence, start + m, end, upper, next_start, bounds.segment_closer
        )
    return spans[-1:] if last_only else spans


def label_count(spans: list[tuple[int, int]]) -> int:
    return sum(end - start + 1 for start, end in spans if end != -1)


def find_turn_opener(marker: list[int], eos: frozenset[int], special: set[int]) -> int | None:
    """The marker's first token where special and no terminator (`<|im_start|>`, gpt-oss's `<|start|>`)."""
    first = marker[0]
    return None if first in eos else first if first in special else None


def find_injected_block(
    first: list[int], second: list[int], marker: list[int], eos: frozenset[int], special: set[int]
) -> InjectedBlock | None:
    """From one tool round tokenized with two different answers: the block between the call's stop and the answer."""
    answer_at = next((k for k, (a, b) in enumerate(zip(first, second, strict=False)) if a != b), None)
    if answer_at is None:
        return None
    opened = [end for start, end in resolve_spans(first, marker, eos) if start < answer_at]
    if not opened or not 0 <= opened[-1] < answer_at - 1:
        return None
    stop = opened[-1]
    block = first[stop + 1 : answer_at]
    if any(token in eos or token == marker[0] for token in block):
        return None
    closer_at = max((k for k, token in enumerate(block) if token in special), default=None)
    if closer_at is None:
        return None
    head = block[0] if block[0] in special and closer_at > 0 else None
    return InjectedBlock(opener=first[stop], head=head, closer=block[closer_at])


def find_segment_closer(sequence: list[int], marker: list[int], eos: frozenset[int], special: set[int]) -> int | None:
    """From one reply tokenized with its reasoning: the special token right before a second marker of the same turn
    (Muse Glimmer's `<|eom|>`)."""
    opener = find_turn_opener(marker, eos, special)
    markers = find_markers(sequence, marker)
    for start, following in zip(markers, markers[1:], strict=False):
        content = start + len(marker)
        if (
            following - 1 >= content
            and sequence[following - 1] in special
            and _first_terminator(sequence, content, following, eos, -1) == -1
            and _next_turn(sequence, content, following, opener, marker) == following
        ):
            return sequence[following - 1]
    return None
