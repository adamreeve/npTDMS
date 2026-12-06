"""Exercise the TDMS raw-index reuse encoding through the public writer."""

from io import BytesIO
import struct

import numpy as np
import pytest

from nptdms import ChannelObject, GroupObject, TdmsFile, TdmsWriter
from nptdms.timestamp import TimestampArray


def raw_indexes(contents, path, index_file=False):
    """Read this object's index marker from each segment's metadata span."""
    encoded_path = path.encode('utf-8')
    encoded_path = struct.pack('<I', len(encoded_path)) + encoded_path
    offset = 0
    result = []
    while offset < len(contents):
        assert contents[offset:offset + 4] == (b'TDSh' if index_file else b'TDSm')
        next_offset, metadata_size = struct.unpack_from('<QQ', contents, offset + 12)
        metadata_start = offset + 28
        metadata_end = metadata_start + metadata_size
        position = contents.find(encoded_path, metadata_start, metadata_end)
        result.append(None if position < 0 else struct.unpack_from('<I', contents, position + len(encoded_path))[0])
        offset = metadata_end if index_file else offset + 28 + next_offset
    assert offset == len(contents)
    return result


raw_timestamps = TimestampArray(np.array(
    [(123, 10), (456, 11)], dtype=[('second_fractions', '<u8'), ('seconds', '<i8')]))


@pytest.mark.parametrize('version', [4712, 4713])
@pytest.mark.parametrize('data', [
    np.array([1, 2], dtype=np.int32),
    np.array([1.25, 2.5], dtype='>f8'),
    np.array([True, False]),
    np.array(['a', 'é']),
    np.array(['2020-01-01', '2020-01-02'], dtype='datetime64[us]'),
    raw_timestamps,
    np.array([], dtype=np.int32),
], ids=['int', 'big-endian', 'bool', 'string', 'datetime', 'raw-timestamp', 'empty'])
def test_repeated_indexes_preserve_values_and_index_file(version, data):
    output = BytesIO()
    index = BytesIO()
    with TdmsWriter(output, version=version, index_file=index) as writer:
        for _ in range(3):
            writer.write_segment(ChannelObject('g', 'a', data))

    initial_size = 28 if data.dtype.kind == 'U' else 20
    expected = [initial_size, 0, 0]
    assert raw_indexes(output.getvalue(), "/'g'/'a'") == expected
    assert raw_indexes(index.getvalue(), "/'g'/'a'", index_file=True) == expected
    actual = TdmsFile.read(BytesIO(output.getvalue()), raw_timestamps=isinstance(data, TimestampArray))
    assert actual.tdms_version == version
    np.testing.assert_array_equal(actual['g']['a'][:], np.concatenate([data] * 3))


def test_changed_chunk_length_writes_a_new_index():
    chunks = [np.arange(n, dtype=np.int32) for n in [2, 3, 3]]
    output = BytesIO()
    with TdmsWriter(output) as writer:
        for chunk in chunks:
            writer.write_segment(ChannelObject('g', 'a', chunk))
    assert raw_indexes(output.getvalue(), "/'g'/'a'") == [20, 20, 0]
    actual = TdmsFile.read(BytesIO(output.getvalue()))
    np.testing.assert_array_equal(actual['g']['a'][:], np.concatenate(chunks))


def test_string_index_includes_encoded_byte_count():
    output = BytesIO()
    with TdmsWriter(output) as writer:
        for value in ['a', 'é', 'ø']:
            writer.write_segment(ChannelObject('g', 'a', [value]))
    assert raw_indexes(output.getvalue(), "/'g'/'a'") == [28, 28, 0]
    actual = TdmsFile.read(BytesIO(output.getvalue()))
    np.testing.assert_array_equal(actual['g']['a'][:], ['a', 'é', 'ø'])


def test_property_only_channels_keep_no_data_indexes():
    output = BytesIO()
    with TdmsWriter(output) as writer:
        for status in ['waiting', 'ready', 'finished']:
            writer.write_segment(ChannelObject('g', 'a', properties={'status': status}))
    assert raw_indexes(output.getvalue(), "/'g'/'a'") == [0xFFFFFFFF] * 3
    actual = TdmsFile.read(BytesIO(output.getvalue()))
    assert len(actual['g']['a']) == 0
    assert actual['g']['a'].properties['status'] == 'finished'


@pytest.mark.parametrize('gap', ['absent', 'no-data', 'empty'])
def test_channel_data_after_a_gap_has_a_full_index(gap):
    output = BytesIO()
    data = np.array([1, 2], dtype=np.int32)
    middle = {
        'absent': GroupObject('other'),
        'no-data': ChannelObject('g', 'a', properties={'status': 'paused'}),
        'empty': ChannelObject('g', 'a', np.array([], dtype=np.int32)),
    }[gap]
    with TdmsWriter(output) as writer:
        writer.write_segment(ChannelObject('g', 'a', data))
        writer.write_segment(middle)
        writer.write_segment(ChannelObject('g', 'a', data))
        writer.write_segment(ChannelObject('g', 'a', data))
    middle_index = {'absent': None, 'no-data': 0xFFFFFFFF, 'empty': 20}[gap]
    assert raw_indexes(output.getvalue(), "/'g'/'a'") == [20, middle_index, 20, 0]
    actual = TdmsFile.read(BytesIO(output.getvalue()))
    np.testing.assert_array_equal(actual['g']['a'][:], np.tile(data, 3))


def test_reordered_channels_and_properties_with_lazy_index_reads(tmp_path):
    path = str(tmp_path / 'data.tdms')
    with TdmsWriter(path, index_file=True) as writer:
        writer.write_segment(ChannelObject('g', 'a', [1, 2]), ChannelObject('g', 'b', [3, 4]))
        writer.write_segment(
            ChannelObject('g', 'b', [5, 6]),
            ChannelObject('g', 'a', [7, 8], properties={'status': 'updated'}))
    for name in ['a', 'b']:
        assert raw_indexes((tmp_path / 'data.tdms').read_bytes(), f"/'g'/'{name}'") == [20, 0]
        assert raw_indexes((tmp_path / 'data.tdms_index').read_bytes(), f"/'g'/'{name}'", True) == [20, 0]
    with TdmsFile.open(path) as actual:
        np.testing.assert_array_equal(actual['g']['a'][1:3], [2, 7])
        np.testing.assert_array_equal(actual['g']['b'][1:3], [4, 5])
        assert actual['g']['a'].properties['status'] == 'updated'


def test_append_session_starts_with_a_full_index(tmp_path):
    path = str(tmp_path / 'data.tdms')
    data = np.arange(3, dtype=np.int32)
    for mode in ['w', 'a']:
        with TdmsWriter(path, mode=mode, index_file=True) as writer:
            writer.write_segment(ChannelObject('g', 'a', data))
            writer.write_segment(ChannelObject('g', 'a', data))
    assert raw_indexes((tmp_path / 'data.tdms').read_bytes(), "/'g'/'a'") == [20, 0, 20, 0]
    with TdmsFile.open(path) as actual:
        np.testing.assert_array_equal(actual['g']['a'][:], np.tile(data, 4))


def test_reopening_a_writer_starts_with_a_full_index(tmp_path):
    path = str(tmp_path / 'data.tdms')
    writer = TdmsWriter(path, mode='a')
    for _ in range(2):
        with writer:
            writer.write_segment(ChannelObject('g', 'a', [1]))
            writer.write_segment(ChannelObject('g', 'a', [2]))
    assert raw_indexes((tmp_path / 'data.tdms').read_bytes(), "/'g'/'a'") == [20, 0, 20, 0]
    np.testing.assert_array_equal(TdmsFile.read(path)['g']['a'][:], [1, 2, 1, 2])


def test_rejected_segment_does_not_change_reused_index():
    output = BytesIO()
    with TdmsWriter(output) as writer:
        writer.write_segment(ChannelObject('g', 'a', [1, 2]))
        size_before = output.tell()
        with pytest.raises(ValueError, match='Duplicate object paths'):
            writer.write_segment(ChannelObject('g', 'a', [1]), ChannelObject('g', 'a', [2]))
        assert output.tell() == size_before
        writer.write_segment(ChannelObject('g', 'a', [3, 4]))
    assert raw_indexes(output.getvalue(), "/'g'/'a'") == [20, 0]
    np.testing.assert_array_equal(TdmsFile.read(BytesIO(output.getvalue()))['g']['a'][:], [1, 2, 3, 4])


def test_changed_data_type_is_not_reused():
    output = BytesIO()
    with TdmsWriter(output) as writer:
        writer.write_segment(ChannelObject('g', 'a', np.array([1], dtype=np.int32)))
        writer.write_segment(ChannelObject('g', 'a', np.array([1], dtype=np.float32)))
    assert raw_indexes(output.getvalue(), "/'g'/'a'") == [20, 20]
    with pytest.raises(ValueError, match="doesn't have the same type"):
        TdmsFile.read(BytesIO(output.getvalue()))


def test_index_write_failure_does_not_reuse_a_stale_data_index():
    class FailingIndex(BytesIO):
        fail = False

        def write(self, data):
            if self.fail:
                self.fail = False
                raise OSError('index write failed')
            return super().write(data)

    output = BytesIO()
    index = FailingIndex()
    with TdmsWriter(output, index_file=index) as writer:
        writer.write_segment(ChannelObject('g', 'a', np.array([1, 2], dtype=np.int32)),
                             ChannelObject('g', 'b', np.array([11], dtype=np.int32)))
        index.fail = True
        with pytest.raises(OSError, match='index write failed'):
            writer.write_segment(ChannelObject('g', 'a', np.array([3], dtype=np.int32)),
                                 ChannelObject('g', 'b', np.array([12, 13], dtype=np.int32)))
        writer.write_segment(ChannelObject('g', 'a', np.array([4, 5], dtype=np.int32)),
                             ChannelObject('g', 'b', np.array([14], dtype=np.int32)))
    # The data segment was written before its index failed. Read the data file
    # directly: repairing the incomplete companion index is the caller's task.
    actual = TdmsFile.read(BytesIO(output.getvalue()))
    np.testing.assert_array_equal(actual['g']['a'][:], np.arange(1, 6))
    np.testing.assert_array_equal(actual['g']['b'][:], np.arange(11, 15))
    assert raw_indexes(output.getvalue(), "/'g'/'a'") == [20, 20, 20]
    assert raw_indexes(output.getvalue(), "/'g'/'b'") == [20, 20, 20]
