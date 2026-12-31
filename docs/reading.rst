Reading TDMS files
==================

To read a TDMS file, create an instance of the :py:class:`~nptdms.TdmsFile`
class using one of the static :py:meth:`nptdms.TdmsFile.read` or :py:meth:`nptdms.TdmsFile.open` methods,
passing the path to the file, or an already opened file.
The :py:meth:`~nptdms.TdmsFile.read` method will read all channel data immediately::

    tdms_file = TdmsFile.read("my_file.tdms")

If using the :py:meth:`~nptdms.TdmsFile.open` method, only the file metadata will be read initially,
and the returned :py:class:`~nptdms.TdmsFile` object should be used as a context manager to keep
the file open and allow channel data to be read on demand::

    with TdmsFile.open("my_file.tdms") as tdms_file:
        # Use tdms_file
        ...

Using an instance of :py:class:`~nptdms.TdmsFile`, groups within the file
can be accessed by indexing into the file with a group name, or all groups
can be retrieved as a list with the :py:meth:`~nptdms.TdmsFile.groups` method::

    group = tdms_file["group name"]
    all_groups = tdms_file.groups()

A group is an instance of the :py:class:`~nptdms.TdmsGroup` class,
and can contain multiple channels of data.
You can access channels in a group by indexing into the group with a channel name
or retrieve all channels as a list with the :py:meth:`~nptdms.TdmsGroup.channels` method::

    channel = group["channel name"]
    all_group_channels = group.channels()

Channels are instances of the :py:class:`~nptdms.TdmsChannel` class
and act like arrays. They can be indexed with an integer index to retrieve
a single value or with a slice to retrieve all data or a subset of data
as a numpy array::

    all_channel_data = channel[:]
    data_subset = channel[100:200]
    first_channel_value = channel[0]

If the channel contains waveform data and has the ``wf_start_offset`` and ``wf_increment``
properties, you can get an array of relative time values for the data using the
:py:meth:`~nptdms.TdmsChannel.time_track` method::

    time = channel.time_track()

In addition, if the ``wf_start_time`` property is set,
you can pass ``absolute_time=True`` to get an array of absolute times in UTC.

A TDMS file, group and channel can all have properties associated with them, so each of the
:py:class:`~nptdms.TdmsFile`, :py:class:`~nptdms.TdmsGroup` and :py:class:`~nptdms.TdmsChannel`
classes provide access to these properties as a dictionary using their ``properties`` attribute::

    # Iterate over all items in the file properties and print them
    for name, value in tdms_file.properties.items():
        print("{0}: {1}".format(name, value))

    # Get a single property value from the file
    property_value = tdms_file.properties["my_property_name"]

    # Get a group property
    property_value = tdms_file["group name"].properties["group_property_name"]

    # Get a channel property
    property_value = tdms_file["group name"]["channel name"].properties["channel_property_name"]

In addition to the properties dictionary,
all groups and channels have ``name`` and ``path`` attributes.
The name is the human readable name of the group or channel, and the path
is the full path to the TDMS object, which includes the group name for channels::

    group = tdms_file["group name"]
    channel = group["channel name"]
    print(group.name)    # Prints "group name"
    print(group.path)    # Prints "/'group name'"
    print(channel.name)  # Prints "channel name"
    print(channel.path)  # Prints "/'group name'/'channel name'"

Reading large files
-------------------

TDMS files are often too large to easily fit in memory so npTDMS offers a few ways to deal with this.
A TDMS file can be opened for reading without reading all the data immediately
using the static :py:meth:`~nptdms.TdmsFile.open` method,
then channel data is read as required::

    with TdmsFile.open(tdms_file_path) as tdms_file:
        channel = tdms_file[group_name][channel_name]
        all_channel_data = channel[:]
        data_subset = channel[100:200]

TDMS files are written in multiple segments, where each segment can in turn have
multiple chunks of data.
For a slice of a fixed-width channel, npTDMS reads the requested range of samples,
or the corresponding rows if channels are interleaved. A stepped slice reads
the span between its endpoints before applying the step. Single index lookups,
variable-length strings and DAQmx channels may still read a whole chunk.

npTDMS also allows streaming data from a file chunk by chunk using
:py:meth:`nptdms.TdmsFile.data_chunks`. This is a generator that produces instances of
:py:class:`~nptdms.DataChunk`.
For example, to compute the mean of a channel::

    channel_sum = 0.0
    channel_length = 0
    with TdmsFile.open(tdms_file_path) as tdms_file:
        for chunk in tdms_file.data_chunks():
            channel_chunk = chunk[group_name][channel_name]
            channel_length += len(channel_chunk)
            channel_sum += channel_chunk[:].sum()
    channel_mean = channel_sum / channel_length

This approach can be useful to stream TDMS data to another format on disk or into a data store.
It's also possible to stream data chunks for a single channel using :py:meth:`nptdms.TdmsChannel.data_chunks`::

    with TdmsFile.open(tdms_file_path) as tdms_file:
        channel = tdms_file[group_name][channel_name]
        for chunk in channel.data_chunks():
            channel_chunk_data = chunk[:]

To compute a statistic every 1024 samples, pass the desired number of samples
to the channel's ``data_chunks`` method. A window may span several chunks in
the file and the last window may contain fewer samples::

    with TdmsFile.open(tdms_file_path) as tdms_file:
        channel = tdms_file[group_name][channel_name]
        for chunk in channel.data_chunks(chunk_size=1024):
            print(chunk.offset, chunk[:].mean())

This limits the number of samples returned at once. For strings and DAQmx data
the reader may still need to read a complete physical chunk for each window.

If you don't need to read the channel data at all and only need to read metadata, you can
also use the static :py:meth:`~nptdms.TdmsFile.read_metadata` method::

    tdms_file = TdmsFile.read_metadata(tdms_file_path)

In cases where you need to work with large arrays of channel data as if all data was in memory,
you can also pass the ``memmap_dir`` argument when reading a file.
This will read data into memory mapped numpy arrays on disk,
and your operating system will then page data in and out of memory as required::

    with tempfile.TemporaryDirectory() as temp_memmap_dir:
        tdms_file = TdmsFile.read(tdms_file_path, memmap_dir=temp_memmap_dir)

Reading objects from part of a file
-----------------------------------

Reading the metadata of a file with many segments can be slow.
If you need to read single objects from a file repeatedly from different processes,
you can read the metadata once with ``byte_ranges=True``,
store the byte ranges of the file needed for each object,
for example in a database, and later read only these parts of the file::

    from io import BytesIO
    from nptdms import TdmsFile, extract_segments

    tdms_file = TdmsFile.read_metadata("my_file.tdms_index", byte_ranges=True)
    byte_ranges = tdms_file["group"]["channel"].byte_ranges()
    # Store the (offset, length) byte ranges, and later:
    data = extract_segments("my_file.tdms", byte_ranges)
    channel = TdmsFile.read(BytesIO(data))["group"]["channel"]

The byte ranges cover the whole segments that contain an object's data and properties,
and any earlier segments their metadata depends on,
so this reads less data when the object is in a small fraction of the file's segments.
The byte ranges of a channel do not include the properties of its group or the file,
for example if these define scaling, but the byte ranges of several objects can be combined with
:py:func:`~nptdms.merge_byte_ranges`.
Byte ranges are only valid for the file as it was read, and must be read again if the file changes.

Timestamps
----------

By default, timestamps are read as numpy datetime64 objects with microsecond precision.
However, TDMS files are capable of storing times with a precision of 2\ :sup:`-64` seconds.
If you need access to this higher precision timestamp data, all methods for constructing a :py:class:`~nptdms.TdmsFile`
accept a ``raw_timestamps`` parameter.
When this is true, any timestamp properties will be returned as a :py:class:`~nptdms.timestamp.TdmsTimestamp`
object. This has ``seconds`` and ``second_fractions`` attributes which are the number of seconds
since the epoch 1904-01-01 00:00:00 UTC, and a positive number of 2\ :sup:`-64` fractions of a second.
This class has methods for converting to a numpy datetime64 object or datetime.datetime. For example::

    >>> timestamp = channel.properties['wf_start_time']
    >>> timestamp
    TdmsTimestamp(3670436596, 11242258187010646344)
    >>> timestamp.seconds
    3670436596
    >>> timestamp.second_fractions
    11242258187010646344
    >>> print(timestamp)
    2020-04-22T21:43:16.609444
    >>> timestamp.as_datetime64('ns')
    numpy.datetime64('2020-04-22T21:43:16.609444037')
    >>> timestamp.as_datetime()
    datetime.datetime(2020, 4, 22, 21, 43, 16, 609444)

When setting ``raw_timestamps`` to true, channels with timestamp data will return data as a
:py:class:`~nptdms.timestamp.TimestampArray` rather than as a ``datetime64`` array.
This is a subclass of ``numpy.ndarray`` with additional properties and an
:py:meth:`~nptdms.timestamp.TimestampArray.as_datetime64` method for converting to a datetime64 array,
and elements in the array are returned as :py:class:`~nptdms.timestamp.TdmsTimestamp` instances::

    >>> timestamp_data = channel[:]
    >>> timestamp_data
    TimestampArray([(8942011409353408512, 3670436596), (9643130391967563776, 3670436596),
                    (9661619779500244992, 3670436596), ..., (1366710545511612416, 3670502040),
                    (1476995959824056320, 3670502040), (1587685994415521792, 3670502040)],
                   dtype=[('second_fractions', '<u8'), ('seconds', '<i8')])
    >> timestamp_data[0]
    TdmsTimestamp(3670436596, 8942011409353408512)
    >>> timestamp_data.seconds
    array([3670436596, 3670436596, 3670436596, ..., 3670502040, 3670502040, 3670502040], dtype=int64)
    >>> timestamp_data.second_fractions
    array([8942011409353408512, 9643130391967563776, 9661619779500244992, ..., 1366710545511612416,
           1476995959824056320, 1587685994415521792], dtype=uint64)
    >>> timestamp_data.as_datetime64('us')
    array(['2020-04-22T21:43:16.484747', '2020-04-22T21:43:16.522755', '2020-04-22T21:43:16.523757', ...,
           '2020-04-23T15:54:00.074089', '2020-04-23T15:54:00.080068', '2020-04-23T15:54:00.086068'],
          dtype='datetime64[us]')

Timestamps in TDMS files are stored in UTC time and npTDMS does not do any timezone conversions.
If timestamps need to be converted to the local timezone,
the arrow package is recommended. For example::

    import datetime
    import arrow

    timestamp = channel.properties['wf_start_time']
    local_time = arrow.get(timestamp.astype(datetime.datetime)).to('local')
    print(local_time.format())

Here we first convert the numpy datetime64 object to Python's built in datetime type before converting it to an arrow time,
then convert it from UTC to the local timezone.

Scaled data
-----------

The TDMS format supports different ways of scaling data, and DAQmx raw data in particular is usually scaled.
The data retrieved from a :py:attr:`~nptdms.TdmsChannel` has scaling applied.
If you have opened a TDMS file with :py:meth:`~nptdms.TdmsFile.read`,
you can access the raw unscaled data with the :py:attr:`~nptdms.TdmsChannel.raw_data` property of a channel.
Note that DAQmx channels may have multiple raw scalers rather than a single raw data channel,
in which case you need to use the :py:attr:`~nptdms.TdmsChannel.raw_scaler_data`
property to access the raw data as a dictionary of scaler id to raw data array.

When you've opened a TDMS file with :py:meth:`~nptdms.TdmsFile.open`, you instead need to use
:py:attr:`~nptdms.TdmsChannel.read_data`, passing ``scaled=False``::

    with TdmsFile.open(tdms_file_path) as tdms_file:
        channel = tdms_file[group_name][channel_name]
        unscaled_data = channel.read_data(scaled=False)

This will return an array of raw data, or a dictionary of scaler id to raw scaler data for DAQmx data.

Conversion to other formats
---------------------------

npTDMS has convenience methods to convert data to Pandas DataFrames or HDF5 files.
The :py:class:`~nptdms.TdmsFile` class has :py:meth:`~nptdms.TdmsFile.as_dataframe` and
:py:meth:`~nptdms.TdmsFile.as_hdf` methods to convert a whole file to a DataFrame or HDF5 file.
In addition there is an :py:meth:`~nptdms.TdmsGroup.as_dataframe` method on :py:class:`~nptdms.TdmsGroup`
and an :py:meth:`~nptdms.TdmsGroup.as_dataframe` method on :py:class:`~nptdms.TdmsChannel`
for converting a single group or channel to a Pandas DataFrame.

By default, ``as_dataframe(time_index=True)`` uses each channel's own relative
time track. If channels start at different times, these relative indices do not
preserve their synchronization. Use ``align_time=True`` to align the channels
on a common time axis measured in seconds from the earliest sample in the
exported file or group::

    dataframe = tdms_file.as_dataframe(time_index=True, align_time=True)

This uses the channels' ``wf_start_time``, ``wf_start_offset`` and
``wf_increment`` properties. Empty channels do not affect the time origin.
All channels must have the required time properties; channels with missing
properties raise ``KeyError`` rather than being silently omitted.
The option also works with ``scaled_data=False`` and ``arrow_dtypes=True``.
It has no effect when ``time_index=False`` or ``absolute_time=True``.
For a single channel, ``align_time=True`` makes the earliest sample time zero.

Thread safety
-------------

When a TDMS file is opened with :py:meth:`~nptdms.TdmsFile.open`, the returned :py:class:`~nptdms.TdmsFile`
object is not thread-safe and reading from it concurrently will result in undefined behaviour.
If you need to read from the same file concurrently you should open a new :py:class:`~nptdms.TdmsFile`
per thread.

When a TDMS file is read with :py:meth:`~nptdms.TdmsFile.read`, the returned :py:class:`~nptdms.TdmsFile`
is safe to read from concurrently as all data has been read from the file upfront.
