"""Partial channel reads should not allocate or read the discarded parts of fixed-width chunks."""
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from nptdms import ChannelObject, TdmsFile, TdmsWriter
from nptdms.test import scenarios


class CountingFile(BytesIO):
    sample_bytes = 0

    def readinto(self, buffer):
        # The reader uses read() for segment tags and readinto() for sample data.
        n = super().readinto(buffer)
        self.sample_bytes += n
        return n


@pytest.mark.parametrize('scenario', [
    scenarios.chunked_segment, scenarios.increase_channel_size, scenarios.alternating_data_objects_with_new_obj_list,
    scenarios.less_data_than_expected, scenarios.incomplete_last_segment, scenarios.scaled_data,
    scenarios.timestamp_data, scenarios.complex_data, scenarios.float_data_with_unit, scenarios.bool_data,
])
def test_read_only_requested_samples(scenario):
    source, expected = scenario().values
    stream = CountingFile(source.get_bytes_io_file().getvalue())
    with TdmsFile.open(stream) as tdms:
        for (group, name), values in expected.items():
            channel = tdms[group][name]
            for start in range(len(values) + 2):
                for stop in range(start, len(values) + 2):
                    stream.sample_bytes = 0
                    actual = channel.read_data(start, stop - start)
                    np.testing.assert_array_equal(actual, values[start:stop])
                    assert actual.dtype == values.dtype
                    assert stream.sample_bytes == len(actual) * channel.data_type.size


def test_partial_reads_with_a_string_channel():
    stream = CountingFile()
    with TdmsWriter(stream) as writer:
        writer.write_segment([ChannelObject('g', 'text', ['a', 'bb', 'ccc']),
                              ChannelObject('g', 'data', np.arange(60, dtype='float64'))])
    stream.seek(0)
    with TdmsFile.open(stream) as tdms:
        # Variable-width text still needs its whole offset table.
        np.testing.assert_array_equal(tdms['g']['text'][1:2], ['bb'])
        stream.sample_bytes = 0
        np.testing.assert_array_equal(tdms['g']['data'][np.int32(23):np.int32(32)], np.arange(23, 32))
        assert stream.sample_bytes == 9 * 8


def test_partial_read_big_endian():
    path = Path(__file__).parent / 'data' / 'big_endian.tdms'
    with TdmsFile.open(path) as tdms:
        channel = tdms['Measured Data']['Phase sweep']
        full = channel[:]
        np.testing.assert_array_equal(channel[3:9], full[3:9])
        np.testing.assert_array_equal(channel[-7::-3], full[-7::-3])


@pytest.mark.parametrize('scenario, row_width', [
    (scenarios.single_segment_with_two_channels_interleaved, 8),
    (scenarios.single_segment_with_interleaved_data_of_different_width, 7),
    (scenarios.chunked_interleaved_segment, 8),
    (scenarios.less_data_than_expected_interleaved, 8),
    (scenarios.incomplete_last_row_of_interleaved_data, 8),
    (scenarios.interleaved_timestamp_data, 32),
    (scenarios.interleaved_timestamp_and_numpy_data, 20),
])
def test_read_only_requested_interleaved_rows(scenario, row_width):
    source, expected = scenario().values
    stream = CountingFile(source.get_bytes_io_file().getvalue())
    with TdmsFile.open(stream) as tdms:
        for (group, name), values in expected.items():
            channel = tdms[group][name]
            for start in range(len(values) + 2):
                for stop in range(start, len(values) + 2):
                    stream.sample_bytes = 0
                    actual = channel[start:stop]
                    np.testing.assert_array_equal(actual, values[start:stop])
                    assert actual.dtype == values.dtype
                    assert stream.sample_bytes == len(actual) * row_width
