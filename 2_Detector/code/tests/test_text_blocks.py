import numpy as np

from pipeline.text_blocks import merge_blocks


def W(x, y, w=40, h=20):
    return [x, y, x + w, y + h]


def test_one_line_is_one_block():
    b = merge_blocks([W(0, 0), W(50, 0), W(100, 2)])
    assert len(b) == 1 and np.allclose(b[0], [0, 0, 140, 22])


def test_paragraph_two_lines_left_aligned():
    b = merge_blocks([W(0, 0), W(50, 0), W(0, 30), W(50, 30, 80)])
    assert len(b) == 1


def test_far_apart_lines_are_two_blocks():
    assert len(merge_blocks([W(0, 0), W(0, 200)])) == 2


def test_big_horizontal_gap_splits_line():
    assert len(merge_blocks([W(0, 0), W(300, 0)])) == 2


def test_title_and_small_text_not_merged():
    # 60 px high title over 15 px text: height ratio > 2
    assert len(merge_blocks([[0, 0, 300, 60], W(0, 70, 40, 15)])) == 2


def test_only_illegible_block_dropped():
    b = merge_blocks([W(0, 0), W(0, 300)], legible=[True, False])
    assert len(b) == 1 and b[0][1] == 0


def test_tiny_block_dropped_and_empty():
    assert len(merge_blocks([W(0, 0, 10, 4)])) == 0
    assert merge_blocks(np.zeros((0, 4))).shape == (0, 4)
