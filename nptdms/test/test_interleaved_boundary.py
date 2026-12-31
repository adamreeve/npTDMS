"""The last, shorter chunk of a segment may be followed by another segment."""
import numpy as np
import pytest

from nptdms import TdmsFile
from nptdms.test.util import GeneratedFile, channel_metadata, segment_objects_metadata


def two_segments():
    source = GeneratedFile()
    toc = ('kTocMetaData', 'kTocNewObjList', 'kTocRawData', 'kTocInterleavedData')
    # One complete chunk and two more rows, then a different segment with four rows.
    for values in (range(1, 7), range(7, 11)):
        data = np.array([(i, -i) for i in values], dtype='<i4')
        source.add_segment(toc, segment_objects_metadata(
            channel_metadata("/'g'/'x'", 3, 4), channel_metadata("/'g'/'y'", 3, 4)),
            data.tobytes(), binary_data=True)
    return source.get_bytes_io_file()


@pytest.mark.parametrize('method', ['read', 'channel', 'cross', 'chunks', 'index'])
def test_interleaved_short_chunk_stops_before_next_segment(method):
    if method == 'read':
        tdms = TdmsFile.read(two_segments())
        np.testing.assert_array_equal(tdms['g']['x'][:], np.arange(1, 11))
        np.testing.assert_array_equal(tdms['g']['y'][:], -np.arange(1, 11))
        return
    with TdmsFile.open(two_segments()) as tdms:
        channel = tdms['g']['x']
        if method == 'channel':
            np.testing.assert_array_equal(channel[:], np.arange(1, 11))
        elif method == 'cross':
            np.testing.assert_array_equal(channel[5:8], [6, 7, 8])
        elif method == 'chunks':
            chunks = list(channel.data_chunks())
            assert [(chunk.offset, len(chunk)) for chunk in chunks] == [(0, 6), (6, 4)]
            np.testing.assert_array_equal(list(channel), np.arange(1, 11))
        else:
            assert channel[3] == 4  # complete chunk before the short one
            assert channel[5] == 6
            assert channel[6] == 7  # must not reuse bytes from the next header


def test_empty_interleaved_segment_preserves_chunk_offsets():
    source = GeneratedFile()
    toc = ('kTocMetaData', 'kTocNewObjList', 'kTocRawData', 'kTocInterleavedData')
    metadata = segment_objects_metadata(
        channel_metadata("/'g'/'x'", 3, 3), channel_metadata("/'g'/'y'", 3, 3))
    for values in (range(1, 4), (), range(4, 7)):
        rows = np.array([(i, -i) for i in values], dtype='<i4')
        source.add_segment(toc, metadata, rows.tobytes(), binary_data=True)
    with TdmsFile.open(source.get_bytes_io_file()) as tdms:
        expected = [(0, 3), (3, 0), (3, 3)]
        chunks = [chunk['g']['x'] for chunk in tdms.data_chunks()]
        assert [(chunk.offset, len(chunk)) for chunk in chunks] == expected
        channel = tdms['g']['x']
        assert [(chunk.offset, len(chunk)) for chunk in channel.data_chunks()] == expected
        np.testing.assert_array_equal(channel[:], np.arange(1, 7))
