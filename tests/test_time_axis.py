from sigqt.align.time_axis import period_clock_to_elapsed_seconds, period_clock_to_sec_left


def test_period_clock_to_sec_left_q1_start():
    # 48:00 left at start
    assert period_clock_to_sec_left(period=1, clock="12:00", is_ot=False) == 48 * 60


def test_period_clock_to_sec_left_q4_end():
    assert period_clock_to_sec_left(period=4, clock="00:00", is_ot=False) == 0


def test_period_clock_to_sec_left_ot_start():
    # sec_left is regulation-seconds-left; at OT start, regulation is over.
    assert period_clock_to_sec_left(period=5, clock="05:00", is_ot=True) == 0


def test_elapsed_monotonic_across_regulation_to_ot():
    # end of Q4
    e_reg_end = period_clock_to_elapsed_seconds(period=4, clock="00:00")
    # start of OT
    e_ot_start = period_clock_to_elapsed_seconds(period=5, clock="05:00")
    assert e_ot_start >= e_reg_end
