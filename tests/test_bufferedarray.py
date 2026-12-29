import pytest
import numpy as np
import audioio.bufferedarray as ba


@pytest.fixture(params=[3, 10])
def frames(request):
    values = np.arange(20).reshape(10, 2)

    class TestArray(ba.BufferedArray):
        def load_buffer(self, offset, nframes, buffer):
            buffer[:] = values[offset:offset+nframes]

    return TestArray(channels=2, frames=len(values),
                     bufferframes=request.param), values


@pytest.mark.parametrize('index', [10, 11, -11, [0, -11], [9, 10], [0, 11]])
def test_invalid_frame_index(frames, index):
    data, values = frames
    with pytest.raises(IndexError):
        data[index]
    assert len(data.buffer) == 0
    np.testing.assert_array_equal(data[0], values[0])
    with pytest.raises(IndexError):
        data[index, 1]


@pytest.mark.parametrize('index', [
    -10, 9, [-1, 0, -10, 9], [], slice(-12, 3), slice(20, 30),
    slice(None, None, -1), slice(12, 2, -2), slice(8, -20, -3),
])
def test_frame_index_matches_array(frames, index):
    data, values = frames
    np.testing.assert_array_equal(data[index], values[index])
    np.testing.assert_array_equal(data[index, 1], values[index, 1])


def test_blocks():
    x = np.arange(100)
    
    n = 0
    for y in ba.blocks(x, 10, 0):
        n += len(y)
    assert n == len(x), 'blocks'
    
    n = 0
    for y in ba.blocks(x, 10, 0, 0, 25):
        n += len(y)
    assert n == 25, 'blocks with stop'
    
    n = 0
    for y in ba.blocks(x, 10, 0, 25, 50):
        n += len(y)
    assert n == 50 - 25, 'blocks with start and stop'
