from vigil.domain.crowd import CrowdDetector, CrowdParams

PARAMS = CrowdParams(min_people=3, min_duration_s=1.0, end_after_s=1.0, window_s=0.4)


def feed(detector: CrowdDetector, counts: list[int], scope: str | None = None) -> None:
    for i, count in enumerate(counts):
        detector.update(i * 0.2, {scope: set(range(count))})


def test_crowd_starts_after_min_duration_and_ends_after_quiet_period():
    detector = CrowdDetector(PARAMS, [None])
    feed(detector, [1] * 3 + [4] * 10 + [1] * 10)
    [event] = detector.events
    assert event.closed
    assert 0.6 <= event.t_start <= 0.8
    assert event.details["peak"] == 4
    assert 2.4 <= event.t_end <= 2.8


def test_short_bursts_are_not_a_crowd():
    detector = CrowdDetector(PARAMS, [None])
    feed(detector, [1, 5, 1, 1, 5, 5, 1, 1, 1, 1])
    assert detector.events == []


def test_one_frame_dip_does_not_end_the_crowd():
    detector = CrowdDetector(PARAMS, [None])
    feed(detector, [4] * 8 + [0] + [4] * 8)
    detector.close()
    assert len(detector.events) == 1


def test_scopes_are_independent():
    detector = CrowdDetector(PARAMS, [None, "hall"])
    for i in range(12):
        detector.update(i * 0.2, {None: {1, 2, 3, 4}, "hall": {1}})
    assert [event.zone for event in detector.events] == [None]
