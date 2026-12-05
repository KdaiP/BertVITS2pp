from bisect import bisect_left

import torch
from torch.nn import functional as F

_QUIET_POWER = 1e-4
_BLOCK_FRAMES = 2048


def _pooled_power(samples, hop):
    return F.avg_pool1d(samples.square().reshape(1, -1), hop, ceil_mode=True)[0]


def _quiet_frames(samples, hop):
    """Classify 20 ms frames on a single grid, counting only real samples in the last frame."""
    if samples.dtype not in (torch.float32, torch.float64):
        blocks = samples.split(_BLOCK_FRAMES * hop)
        return torch.cat([_pooled_power(block, hop) < _QUIET_POWER for block in blocks])

    whole = samples.numel() // hop * hop
    frames = samples[:whole].view(-1, hop)
    # A full frame's mean square is its squared L2 norm divided by hop.
    cutoff = (hop * _QUIET_POWER) ** 0.5
    norms = torch.linalg.vector_norm(frames, dim=1)
    quiet = norms < cutoff
    # Near the cutoff, summing hop rounded squares in a different order can flip the decision.
    tolerance = hop * torch.finfo(samples.dtype).eps * cutoff
    borderline = ((norms - cutoff).abs() <= tolerance).nonzero().flatten()
    for i in range(0, borderline.numel(), _BLOCK_FRAMES):
        indices = borderline[i : i + _BLOCK_FRAMES]
        squared = frames.index_select(0, indices).square_()
        quiet[indices] = F.avg_pool1d(squared, hop)[:, 0] < _QUIET_POWER
    if whole < samples.numel():
        quiet = torch.cat((quiet, _pooled_power(samples[whole:], hop) < _QUIET_POWER))
    return quiet


def _silences(samples, hop, min_pause):
    quiet = _quiet_frames(samples, hop).cpu()
    # Padding with voiced frames pairs the edges of leading and trailing silence as well.
    edges = F.pad(quiet, (1, 1)).diff().nonzero().view(-1, 2)
    length = samples.numel()
    edges.mul_(hop).clamp_max_(length)
    left, right = edges.unbind(1)
    return edges[(left == 0) | (right == length) | (right - left >= min_pause)].tolist()


def _quiet_cut(samples, hop, target, low, high):
    """Find a sustained dip, then place the boundary where both adjacent samples are quiet."""
    if low == high:
        return low
    # Frame i is centered at i * hop + hop // 2.
    first = max(0, (low - hop // 2 + hop - 1) // hop)
    stop = (high - hop // 2) // hop + 1
    if first < stop:
        # Two neighboring frames per side give the centered 100 ms average.
        offset = max(0, first - 2)
        power = _pooled_power(samples[offset * hop : (stop + 2) * hop], hop)
        smooth = F.avg_pool1d(power[None, :], 5, stride=1, padding=2, count_include_pad=False)[0]
        window = smooth[first - offset : stop - offset].cpu()
        center = min(max(target // hop - first, 0), window.numel() - 1)
        best = int(window.argmin())
        if window[center] > 2 * window[best] + 1e-10:
            target = (first + best) * hop + hop // 2

    # Limit the sample-level adjustment to 5 ms and keep the target on a flat waveform.
    low, high = max(low, target - hop // 4), min(high, target + hop // 4)
    if low == high:
        return target
    amplitude = samples[low - 1 : high + 1].abs()
    peaks = torch.maximum(amplitude[:-1], amplitude[1:]).cpu()
    best = int(peaks.argmin())
    return low + best if peaks[best] < peaks[target - low] else target


def _candidate_pauses(start, end, pauses, max_samples, minimum, phrase_pause):
    """Use phrase pauses alone if they can cover the span with clips of the desired lengths."""
    reachable = [start]
    phrase_pauses = []
    for left, right in pauses:
        if right - left < phrase_pause:
            continue
        phrase_pauses.append((left, right))
        # The earliest reachable start within the cap gives the longest possible clip.
        i = bisect_left(reachable, left - max_samples)
        if i == len(reachable):
            return pauses
        if left - reachable[i] >= minimum:
            reachable.append(right)
    i = bisect_left(reachable, end - max_samples)
    return phrase_pauses if i < len(reachable) and end - reachable[i] >= minimum else pauses


def _pause_groups(start, end, pauses, max_samples, minimum, phrase_pause):
    """Select pauses over the whole span before placing any unavoidable cuts in speech."""
    if end - start <= max_samples or not pauses:
        yield start, end
        return

    candidates = _candidate_pauses(start, end, pauses, max_samples, minimum, phrase_pause)
    boundaries = [(start, start), *candidates, (end, end)]
    last = len(boundaries) - 1
    # Each entry describes the best plan starting just after that boundary.
    costs = [(0, 0, 0, 0, 0)] * len(boundaries)
    following = [last] * len(boundaries)
    for i in range(last - 1, -1, -1):
        best = None
        forced = 0
        # A suffix that already fits needs no internal boundaries.
        first = last if end - boundaries[i][1] <= max_samples else i + 1
        for j in range(first, last + 1):
            left, right = boundaries[j]
            # Each uninterrupted stretch needs this many cuts even if we use every pause.
            stretch = left - boundaries[j - 1][1]
            forced += (stretch - 1) // max_samples
            pieces = 1 + forced
            length = left - boundaries[i][1]
            if length > pieces * max_samples:
                # Skipping these pauses would add a cut in speech. Extending the group cannot undo it.
                break
            # At equal shortfall, prefer phrase pauses and fewer clips. Break ties by pause duration
            # and then by how evenly the audio is divided.
            shortfall, brief_pauses, clips, negative_pause_length, squared_lengths = costs[j]
            cost = (
                shortfall + max(0, minimum - length),
                brief_pauses + (j < last and right - left < phrase_pause),
                clips + pieces,
                negative_pause_length - (right - left),
                squared_lengths + length * length // pieces,
            )
            if best is None or cost < best:
                best, following[i] = cost, j
        costs[i] = best

    i = 0
    while i < last:
        j = following[i]
        yield boundaries[i][1], boundaries[j][0]
        i = j


def _split_to_fit(start, end, samples, hop, max_samples, minimum):
    """Keep the waveform contiguous when a planned group still needs splitting."""
    pieces = (end - start + max_samples - 1) // max_samples
    radius = min(100 * hop, max_samples // 5)
    while pieces > 1:
        target = start + (end - start) // pieces
        # Leave enough room for every remaining piece, even when a quieter dip is off center.
        low = max(start + minimum, end - (pieces - 1) * max_samples, target - radius)
        high = min(start + max_samples, end - (pieces - 1) * minimum, target + radius)
        cut = _quiet_cut(samples, hop, target, low, high)
        yield start, cut
        start = cut
        pieces -= 1
    yield start, end


def _join_short_spans(spans, rate, max_samples, minimum):
    """Attach a brief phrase across its shorter neighboring pause when both fit."""
    max_gap = 2 * rate
    joined = []
    for i, (start, end) in enumerate(spans):
        if end - start < minimum:
            left_gap = right_gap = max_gap + 1
            if joined and end - joined[-1][0] <= max_samples:
                left_gap = start - joined[-1][1]
            if i + 1 < len(spans) and spans[i + 1][1] - start <= max_samples:
                right_gap = spans[i + 1][0] - end
            if left_gap <= min(right_gap, max_gap):
                joined[-1] = joined[-1][0], end
                continue
            if right_gap <= max_gap:
                spans[i + 1] = start, spans[i + 1][1]
                continue
        joined.append((start, end))
    return joined


def slice_intervals(audio, rate, max_duration, *, slice_short_audio=True):
    """Yield ordered (start, end) sample offsets for a mono waveform, including edge silence."""
    length = audio.size(-1)
    if not length:
        return
    max_samples = int(min(rate * max_duration, length))
    if max_samples < 1:
        raise ValueError("max_duration must allow at least one audio sample")

    if not slice_short_audio and length <= max_samples:
        yield 0, length
        return

    hop = max(1, round(rate * 0.02))
    samples = audio.detach().reshape(length)
    long_pause = round(rate * 0.8)
    phrase_pause = round(rate * 0.3)
    minimum = max(1, min(round(3 * rate), max_samples // 2))
    spans = []
    pauses = []
    start = 0
    min_pause = round(rate * 0.1) if length > max_samples else long_pause
    silences = _silences(samples, hop, min_pause)
    silences.append((length, length))  # Flush the last span at the end of the recording.
    for left, right in silences:
        if left == 0 or right == length or right - left >= long_pause:
            if start < left:
                for begin, stop in _pause_groups(start, left, pauses, max_samples, minimum, phrase_pause):
                    spans.extend(_split_to_fit(begin, stop, samples, hop, max_samples, minimum))
            start = right
            pauses.clear()
        else:
            pauses.append((left, right))
    spans = _join_short_spans(spans, rate, max_samples, minimum)

    padding = round(rate * 0.25)
    for i, (start, end) in enumerate(spans):
        before = (start - spans[i - 1][1]) // 2 if i else start
        after = (spans[i + 1][0] - end) // 2 if i + 1 < len(spans) else length - end
        head, tail = min(padding, before), min(padding, after)
        # Share the remaining duration between the two edges without cutting speech.
        room = max_samples - (end - start)
        head = min(head, max(room // 2, room - tail))
        yield start - head, end + min(tail, room - head)
