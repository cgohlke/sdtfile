# sdtfile.py

# Copyright (c) 2007-2026, Christoph Gohlke
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

# Any code or documentation derived from this source or its documentation,
# including ports, translations, and reimplementations, whether produced by
# humans or AI, MUST retain the above copyright notice and the full
# BSD-3-Clause license text.

"""Read and write Becker & Hickl SDT files.

Sdtfile is a Python library to read SDT files produced by Becker & Hickl
SPCM software and write photon-count histogram images with selected metadata
to SDT files. SDT files contain time correlated single photon counting
instrumentation parameters and measurement data.

`Becker & Hickl GmbH <http://www.becker-hickl.de/>`_ is a manufacturer of
equipment for photon counting.

:Author: `Christoph Gohlke <https://www.cgohlke.com>`_
:License: BSD-3-Clause
:Version: 2026.12.4
:DOI: `10.5281/zenodo.10125608 <https://doi.org/10.5281/zenodo.10125608>`_

Quickstart
----------

Install the sdtfile package and all dependencies from the
`Python Package Index <https://pypi.org/project/sdtfile/>`_::

    python -m pip install -U sdtfile[all]

See `Examples`_ and `Documentation <https://www.cgohlke.com/docs/sdtfile/>`_
for using the programming interface.

Source code and support are available on
`GitHub <https://github.com/cgohlke/sdtfile>`_.

Requirements
------------

This revision was tested with the following requirements and dependencies
(other versions may work):

- `CPython <https://www.python.org>`_ 3.12.10, 3.13.17, 3.14.10, 3.15.2 64-bit
- `Numpy <https://pypi.org/project/numpy>`_ 2.5.5
- `Xarray <https://pypi.org/project/xarray>`_ 2026.12.0 (optional)
- `Imagecodecs <https://pypi.org/project/imagecodecs/>`_ 2026.11.11
  (optional for LZ4 compressed data blocks)
- `Lz4 <https://pypi.org/project/lz4/>`_ 4.4.5
  (optional alternative to imagecodecs for LZ4 compressed data blocks)

Revisions
---------

2026.12.4

- Read SdtFile.data items lazily (breaking).
- Add DataBlock class to read data blocks on demand via SdtFile.blocks.
- Deprecate SdtFile.data and times properties in favor of SdtFile.blocks.
- Return tuples for SdtFile.measure_info and block_headers (breaking).
- Return bin indices in SdtFile.times if time axis is unknown (breaking).
- Return read-only views of uncompressed blocks in memory-mapped files.
- Raise SdtFileError (a ValueError) for corrupted or unreadable files.
- Fix reading setup records with multiple items.
- Suffix FileInfo attributes conflicting with str with underscore (breaking).
- Validate file header checksum.
- Add imread function.

2026.11.6

- Fix reading files with more than 32767 data blocks.
- Fix BlockNo.module bit mask and repr (breaking).
- Pad truncated uncompressed data blocks with zeros.
- Return writable arrays for compressed data blocks.
- Read compressed data block to end of file if next_block_offs is invalid.
- Raise ValueError for invalid meas_desc_block_no, info, and setup blocks.
- Sanitize contents and validate adc_re in sdtwrite.

2026.10.14

- Limit decompressed data block size to block_length.
- Log warnings and recover data for unexpected block sizes.
- Raise ValueError for invalid meas_mode in sdtwrite.

2026.7.30

- Add sdtwrite function.
- Support SET files without measurement description and data blocks.

2026.7.17

- Fix decompression of LZ4-compressed data blocks.
- Add fallback to lz4 module if imagecodecs is not installed.

2026.7.12

- …

Refer to the CHANGES file for older revisions.

Notes
-----

SDT files begin with a FILE_HEADER containing byte offsets to four sections:
an ASCII info block, a setup block (ASCII and/or binary instrument parameters),
one or more MEASURE_INFO records (CFD/TAC/ADC settings, scan geometry,
timestamps, module identity), and one or more data blocks each preceded by a
BLOCK_HEADER encoding the creation mode, content type (FLIM image, FCS, MCS,
etc.), and element dtype. The data blocks are photon-count histograms shaped
from MEASURE_INFO fields, typically ``(image_y, image_x, adc_re)`` of type
uint16/uint32, and may be ZIP or LZ4-compressed.

Currently "Flow Data" are not supported.

References
----------

1. W Becker. The bh TCSPC Handbook. 9th Edition. Becker & Hickl GmbH 2021.
   pp 879.
   https://www.becker-hickl.com/literature/documents/flim/the-bh-tcspc-handbook-9th-edition-2021/
2. SPC_data_file_structure.h header file.
   Part of the Becker & Hickl SPCM software installation.
   https://www.becker-hickl.com/products/spcm-data-acquisition-software/

Examples
--------

Import functions and classes used in these examples:

>>> from sdtfile import SdtFile, imread, sdtwrite

Read image and metadata from an "SPC Setup & Data File":

>>> with SdtFile('image.sdt') as sdt:
...     header = sdt.header
...     info = sdt.info
...     mi = sdt.measure_info[0]
...     assert len(sdt.blocks) == 1
...     block = sdt.blocks[0]  # first data block
...     coords = block.coords
...     image = block.asarray()
...
>>> int(header.revision)
588
>>> info.id[1:-1]
'SPC Setup & Data File'
>>> float(mi.tac_r)  # TAC range in seconds  # doctest: +NUMBER
5.0e-08
>>> block
<DataBlock 0 PAGE_BLOCK (128, 128, 256) uint16>
>>> block.sizes  # 'H' is the TCSPC histogram bins axis
{'Y': 128, 'X': 128, 'H': 256}
>>> coords['H'].shape
(256,)
>>> image.shape
(128, 128, 256)

Write image and select metadata to an SDT file:

>>> sdtwrite(
...     'image_out.sdt',
...     image,
...     tac_r=mi.tac_r,  # required; other metadata are optional
...     tac_g=mi.tac_g,
...     col_t=mi.col_t,
...     pix_time=mi.pix_time,
...     compress=True,
... )

Read the written image back using the high-level imread function and
compare it to the original image:

>>> import numpy
>>> numpy.array_equal(imread('image_out.sdt'), image)
True

Read data and metadata from an "SPC Setup & Data File" with multiple data sets:

>>> with SdtFile('fluorescein.sdt') as sdt:
...     setup = sdt.setup
...     assert len(sdt.blocks) == 4
...     data = sdt.blocks[3].asarray()  # last data block
...
>>> int(setup.bh_bin_hdr['soft_rev'])
850
>>> data.shape
(1, 1024)

Read image data from an "SPC FCS Data File" as an xarray DataArray:

>>> with SdtFile('fcs.sdt') as sdt:
...     info = sdt.info
...     assert len(sdt.blocks) == 1
...     xarr = sdt.blocks[0].asxarray()
...
>>> info.id[1:-1]
'SPC FCS Data File'
>>> xarr
<xarray.DataArray (Y: 512, X: 512, H: 256)> Size: 134MB
array([[[0, 0, 0, ..., 0, 0, 0],
        ...
        [0, 0, 0, ..., 0, 0, 0]]], shape=(512, 512, 256), dtype=uint16)
Coordinates:
    * H        (H) float64 2kB 0.0 3.909e-11 7.818e-11 ... 9.929e-09 9.968e-09
Dimensions without coordinates: Y, X
Attributes:
    index:             0
    mode:              FIFO_DATA_FROM_FILE
    contents:          IMG_BLOCK
    tac_r:             5.0033573728569536e-08
    tac_g:             5
    adc_re:            256
    col_t:             0.5
    pix_time:          1.500000053056283e-06
    tcspc_resolution:  3.908872947544495e-11
    frequency:         81766656.0

View the image and metadata in an SDT file from the console::

    $ python -m sdtfile image.sdt

"""

from __future__ import annotations

__version__ = '2026.12.4'

__all__ = [
    'BlockNo',
    'BlockType',
    'DataBlock',
    'FileInfo',
    'FileRevision',
    'SdtFile',
    'SdtFileError',
    'SetupBlock',
    '__version__',
    'imread',
    'sdtwrite',
]

import contextlib
import datetime
import io
import logging
import math
import mmap
import os
import struct
import sys
import threading
import warnings
import zipfile
import zlib
from collections.abc import Sequence
from functools import cached_property
from typing import TYPE_CHECKING, ClassVar, final, overload

import numpy

if TYPE_CHECKING:
    from types import ModuleType, TracebackType
    from typing import IO, Any, Literal, Self

    from numpy.typing import ArrayLike, DTypeLike, NDArray
    from xarray import DataArray

type Record = list[tuple[str, str]]
type Record1 = list[tuple[str, str | Record]]
type Record2 = list[tuple[str, str | Record | Record1]]


@overload
def imread(
    file: str | os.PathLike[str] | IO[bytes],
    /,
    block: int = 0,
    *,
    memmap: bool = False,
    asxarray: Literal[False] = ...,
) -> NDArray[Any]: ...


@overload
def imread(
    file: str | os.PathLike[str] | IO[bytes],
    /,
    block: int = 0,
    *,
    memmap: bool = False,
    asxarray: Literal[True],
) -> DataArray: ...


def imread(
    file: str | os.PathLike[str] | IO[bytes],
    /,
    block: int = 0,
    *,
    memmap: bool = False,
    asxarray: bool = False,
) -> NDArray[Any] | DataArray:
    """Return data block from SDT file.

    Parameters:
        file:
            Name of SDT file or seekable binary stream.
        block:
            Index of data block to return.
            By default, the first data block in the file is returned.
        memmap:
            Map file into memory.
            Ignored if memory mapping is not available or if the stream does
            not support it.
        asxarray:
            Return data as xarray.DataArray instead of numpy.ndarray.

    Returns:
        :
            Data block as numpy array or xarray DataArray.

    Raises:
        SdtFileError: File is corrupted or truncated.
        IndexError: Block index is out of range.
        NotImplementedError: File type is not supported.

    """
    with SdtFile(file, memmap=memmap) as sdt:
        datablock = sdt.blocks[block]
        if asxarray:
            return datablock.asxarray()
        return datablock.asarray()


class BinaryFile:
    """Binary file.

    :Version: 2026.12.4

    Parameters:
        file:
            File name, seekable binary stream, fsspec OpenFile, or mmap.
        mode:
            File open mode if ``file`` is a file name.
            If not specified, defaults to ``'r'``. Files are always opened
            in binary mode.
            Ignored for streams and other file objects.
        memmap:
            Map file into memory.
            Ignored if memory mapping is not available or if the stream does
            not support it.
            ``mmap.mmap`` objects are always accessed directly.

    Notes:
        Memory mapping can improve random-access read performance on large
        files or repeated reads of the same file regions by reducing syscall
        overhead and data copying.
        For sequential one-pass reads, regular buffered I/O may be faster.

        File access is not thread-safe unless the file is memory-mapped
        or ``set_lock(True)`` was called.

        This class is shared (inlined) among many modules, for example,
        czifile, liffile, sdtfile, orifile, obffile, ptufile, and fbdfile.

    Raises:
        TypeError:
            File is a text stream, or an unsupported type.
        ValueError:
            Invalid file name, extension, or stream.
            File stream is not seekable.

    """

    _fh: IO[bytes]
    _mm: mmap.mmap | None
    _mv: memoryview | None  # view of _mm
    _path: str  # absolute path of file
    _name: str  # name of file or handle
    _close: bool  # file needs to be closed
    _closed: bool  # file is closed
    _memmap: bool  # open companion files using memmap
    _lock: contextlib.AbstractContextManager[Any]
    _ext: ClassVar[set[str]] = set()  # valid extensions, empty for any

    def __init__(
        self,
        file: str | os.PathLike[str] | IO[bytes] | mmap.mmap,
        /,
        *,
        mode: Literal['r', 'r+'] | None = None,
        memmap: bool = False,
    ) -> None:

        self._mm = None
        self._mv = None
        self._path = ''
        self._name = 'Unnamed'
        self._close = False
        self._closed = False
        self._memmap = bool(memmap)
        self._lock = contextlib.nullcontext()

        if isinstance(file, str | os.PathLike):
            ext = os.path.splitext(file)[-1].lower()
            if self._ext and ext not in self._ext:
                msg = f'invalid file extension: {ext!r} not in {self._ext!r}'
                raise ValueError(msg)
            if mode is None:
                mode = 'r'
            else:
                if mode[-1:] == 'b':
                    # accept 'rb'/'r+b'
                    mode = mode[:-1]  # type: ignore[assignment]
                if mode not in {'r', 'r+'}:
                    msg = f'invalid {mode=!r}'
                    raise ValueError(msg)
            self._path = os.path.abspath(file)
            self._close = True
            self._fh = open(self._path, mode + 'b')  # noqa: SIM115

        elif hasattr(file, 'seek'):
            # binary stream: open file, BytesIO, fsspec LocalFileOpener
            if isinstance(file, io.TextIOBase):  # type: ignore[unreachable]
                msg = (  # type: ignore[unreachable]
                    f'{file=!r} is not open in binary mode'
                )
                raise TypeError(msg)

            self._fh = file  # type: ignore[assignment]
            if not self._is_seekable(self._fh):
                msg = f'{file=!r} is not seekable'
                raise ValueError(msg)
            self._path = self._file_path(file)

        elif hasattr(file, 'open'):
            # fsspec OpenFile
            self._fh = file.open()
            self._close = True
            fh: object = self._fh
            if isinstance(fh, io.TextIOBase):
                with contextlib.suppress(Exception):
                    fh.close()
                msg = f'{file=!r} is not open in binary mode'
                raise TypeError(msg)
            if not self._is_seekable(self._fh):
                with contextlib.suppress(Exception):
                    self._fh.close()
                msg = f'{file=!r} is not seekable'
                raise ValueError(msg)
            self._path = self._file_path(file)

        else:
            msg = f'cannot handle {type(file)=}'
            raise TypeError(msg)

        name = getattr(file, 'name', None)
        if isinstance(name, str | os.PathLike) and os.fspath(name):
            self._name = os.path.basename(name)
        elif self._path:
            self._name = os.path.basename(self._path)
        else:
            self._name = type(file).__name__

        _fh: Any = self._fh
        if isinstance(_fh, mmap.mmap):
            # mmap objects lack readinto and writable
            self._mm = _fh
            self._mv = memoryview(self._mm)
        elif memmap:
            try:
                access = (
                    mmap.ACCESS_WRITE
                    if self._fh.writable()
                    else mmap.ACCESS_READ
                )
                self._mm = mmap.mmap(self._fh.fileno(), 0, access=access)
                self._mv = memoryview(self._mm)
            except (OSError, ValueError, AttributeError):
                # empty file or stream without file descriptor
                pass

    @staticmethod
    def _is_seekable(fh: Any, /) -> bool:
        """Return whether file handle supports random access."""
        try:
            fh.tell()
            # e.g. fsspec HTTPStreamFile for servers without range requests
            seekable = getattr(fh, 'seekable', None)
            return seekable is None or bool(seekable())
        except Exception:
            return False

    @staticmethod
    def _file_path(file: Any, /) -> str:
        """Return path of file object, absolute if on local file system."""
        path = getattr(file, 'path', None)
        if isinstance(path, str) and path:
            protocol = getattr(getattr(file, 'fs', None), 'protocol', 'file')
            if isinstance(protocol, str):
                protocol = (protocol,)
            if 'file' in protocol or 'local' in protocol:
                return os.path.abspath(path)
            return path
        name = getattr(file, 'name', None)
        if isinstance(name, str | os.PathLike) and os.fspath(name):
            return os.path.abspath(name)
        return ''

    @property
    def filehandle(self) -> IO[bytes]:
        """File handle."""
        return self._fh

    @property
    def filepath(self) -> str:
        """Absolute path to file, or empty string if no path is available."""
        return self._path

    @property
    def filename(self) -> str:
        """Basename of file path, or empty string if no path is available."""
        return os.path.basename(self._path)

    @property
    def dirname(self) -> str:
        """Directory containing file, or empty string if no path available."""
        return os.path.dirname(self._path)

    @property
    def name(self) -> str:
        """Display name of file."""
        return self._name

    @name.setter
    def name(self, value: str) -> None:
        self._name = value

    @property
    def attrs(self) -> dict[str, Any]:
        """Selected metadata as dict."""
        return {'name': self.name, 'filepath': self.filepath}

    @property
    def lock(self) -> contextlib.AbstractContextManager[Any]:
        """Lock for thread-safe file access."""
        return self._lock

    def set_lock(self, enabled: bool, /) -> None:  # noqa: FBT001
        """Enable or disable thread-safe file access.

        Parameters:
            enabled:
                If true, use a threading.RLock, else a no-op lock.
                Has no effect when memory-mapped I/O is active.
                Do not call while other threads access the file.

        """
        if self._mm is not None:
            return
        self._lock = threading.RLock() if enabled else contextlib.nullcontext()

    def _write_at(
        self, offset: int, data: bytes | bytearray | memoryview, /
    ) -> None:
        """Write bytes to file at given offset.

        Parameters:
            offset: Byte offset from start of file.
            data: Data to write.

        """
        mv = self._mv
        if mv is not None and not mv.readonly:
            # slicing would silently write at negative or clipped offsets
            end = offset + len(data)
            if offset < 0 or end > len(mv):
                msg = (
                    f'cannot write {len(data)} bytes at {offset=} past end '
                    f'of memory-mapped file of size {len(mv)}'
                )
                raise ValueError(msg)
            mv[offset:end] = data
        else:
            # regular streams reject negative offsets
            with self._lock:
                self._fh.seek(offset)
                self._fh.write(data)
            self.__dict__.pop('filesize', None)

    def _read_at(self, offset: int, size: int, /) -> bytes | memoryview:
        """Read bytes from file at given offset.

        For memory-mapped files, returned bytes are exposed as a
        ``memoryview`` of the mapping. Keeping that view alive may keep
        the memory map (and associated file resources/lock) alive.

        Parameters:
            offset: Byte offset from start of file.
            size: Number of bytes to read. If ``-1``, read to end of file.

        """
        # hot path for small reads; regular streams reject bad arguments
        mv = self._mv
        if mv is not None:
            if offset < 0 or size < 0:
                # slicing would silently misread; size=-1 reads to end
                if offset < 0 or size < -1:
                    msg = f'{offset=} < 0 or {size=} < -1'
                    raise ValueError(msg)
                return mv[offset:]
            return mv[offset : offset + size]
        # do not allocate more than available for corrupted sizes
        # size = min(size, max(0, self.filesize - offset))
        fh = self._fh
        with self._lock:
            fh.seek(offset)
            return fh.read(size)

    def _read_into(self, offset: int, buffer: NDArray[numpy.uint8], /) -> int:
        """Read bytes from file at given offset into existing buffer.

        Parameters:
            offset: Byte offset from start of file.
            buffer: Flat, writable uint8 numpy array to read into.

        Returns:
            Number of bytes read.

        """
        # hot path for bulk reads shared by many modules: keep it minimal.
        # Buffered streams fill the buffer in one readinto call until EOF;
        # do not add short-read loops or typed-buffer handling here.
        nbytes = len(buffer)
        mv = self._mv
        if mv is not None:
            if offset < 0:
                # slicing would silently index from the end of the map
                msg = f'{offset=} < 0'
                raise ValueError(msg)
            n = min(nbytes, max(0, len(mv) - offset))
            buffer[:n] = numpy.frombuffer(mv[offset : offset + n], numpy.uint8)
            return n

        fh = self._fh
        with self._lock:
            fh.seek(offset)
            try:
                return fh.readinto(buffer)  # type: ignore[attr-defined, no-any-return]
            except (AttributeError, io.UnsupportedOperation):
                # stream without readinto; do not swallow real I/O errors
                data = fh.read(nbytes)
                buffer[: len(data)] = numpy.frombuffer(data, numpy.uint8)
                return len(data)

    def _read_array(
        self,
        offset: int,
        count: int,
        dtype: DTypeLike,
        *,
        copy: bool = False,
        writable: bool = False,
        truncate: bool | None = False,
    ) -> NDArray[Any]:
        """Read numpy array from file at given offset.

        For memory-mapped files, returned data are exposed directly as a
        NumPy array view of the mapping (zero copy). Keeping that array alive
        may keep the memory map (and associated file resources/lock) alive.

        Parameters:
            offset:
                Byte offset from start of file.
            count:
                Number of elements to read. If ``-1``, read to end of file.
            dtype:
                Array element type.
            copy:
                If true, always return a detached copy in main memory.
                For memory-mapped files, bypass the direct-view fast path.
            writable:
                By default, return read-only array from memory-mapped file.
                Prevents accidental modification of underlying writable file.
                Arrays from read-only memory maps are always read-only.
                Has no effect for non-memory-mapped files (always writable).
            truncate:
                Allow partial reads of array.
                If None, log error on partial read.

        """
        dtype = numpy.dtype(dtype)
        itemsize = dtype.itemsize

        mv = self._mv
        if mv is not None:
            if offset < 0 or count < -1:
                # slicing would silently misread, regular streams raise
                msg = f'{offset=} < 0 or {count=} < -1'
                raise ValueError(msg)
            if count == -1:
                count = max(0, (len(mv) - offset) // itemsize)
            nbytes = count * itemsize
            size = min(nbytes, max(0, len(mv) - offset))
            n = size - size % itemsize
            if copy:
                # ndarray.copy is slow for structured dtypes
                array = numpy.frombuffer(
                    bytearray(mv[offset : offset + n]), dtype
                )
            else:
                array = numpy.frombuffer(mv[offset : offset + n], dtype)
                if not writable and array.flags.writeable:
                    array.flags.writeable = False
        elif count > -1:
            # read directly, routing through _read_into adds per-call overhead
            fh = self._fh
            nbytes = count * itemsize
            # do not allocate more than available for corrupted sizes
            # available = max(0, (self.filesize - offset) // itemsize)
            # array = numpy.empty(min(count, available), dtype)
            array = numpy.empty(count, dtype)
            with self._lock:
                fh.seek(offset)
                # array.data builds slow temporary format for structured dtypes
                n = fh.readinto(array)  # type: ignore[attr-defined]
        else:
            if count < -1:
                msg = f'{count=} < -1'
                raise ValueError(msg)
            fh = self._fh
            with self._lock:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                count = max(0, (size - offset) // itemsize)
                nbytes = count * itemsize
                array = numpy.empty(count, dtype)
                fh.seek(offset)
                n = fh.readinto(array)  # type: ignore[attr-defined]

        if n != nbytes:
            array = array[: n // itemsize]
            msg = f'expected {count} items, got {n // itemsize}'
            if truncate is None:
                logging.getLogger(__name__.split('.', 1)[0]).error(msg)
            elif not truncate:
                raise ValueError(msg)

        return array

    @cached_property
    def filesize(self) -> int:
        """Size of file in bytes."""
        if self._mm is not None:
            return len(self._mm)
        fh = self._fh
        if not fh.writable():
            # fstat does not see unflushed writes
            try:
                return os.fstat(fh.fileno()).st_size
            except (AttributeError, io.UnsupportedOperation, OSError):
                pass
        with self._lock:
            pos = fh.tell()
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(pos)
        return size

    @property
    def writable(self) -> bool:
        """File is open for writing."""
        if self._mv is not None:
            return not self._mv.readonly
        return self._fh.writable()

    @property
    def memmapped(self) -> bool:
        """File is memory-mapped."""
        return self._mm is not None

    @property
    def closed(self) -> bool:
        """File is closed."""
        return self._closed

    def close(self) -> None:
        """Close file."""
        self._closed = True  # always report file as closed
        self._mv = None  # do not release(), threads may hold local refs
        if self._mm is not None and self._mm is not self._fh:  # type: ignore[comparison-overlap]
            with contextlib.suppress(Exception):
                self._mm.close()
        if self._close:
            with contextlib.suppress(Exception):
                self._fh.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        return f'<{self.__class__.__name__} {self._name!r}>'


class SdtFileError(ValueError):
    """Exception to indicate invalid SDT file structure."""


@final
class SdtFile(BinaryFile):
    """Becker & Hickl SDT file.

    Parameters:
        file:
            File name or seekable binary stream.
        mode:
            File open mode if ``file`` is a file name.
            If not specified, defaults to ``'r'``. Files are always opened
            in binary mode.
            ``'r+'`` opens the file for updating, but the reader does not
            write to the file and returns read-only memory-mapped arrays.
        memmap:
            Map file into memory.
            Ignored if memory mapping is not available or if the stream does
            not support it.

    Raises:
        SdtFileError: File is corrupted or truncated.
        NotImplementedError: File type is not supported.

    """

    header: numpy.recarray[Any, Any]
    """File header of type FILE_HEADER."""

    info: FileInfo
    """File info string and attributes."""

    setup: SetupBlock | None
    """Setup block ascii and binary data."""

    measure_info: tuple[numpy.recarray[Any, Any], ...]
    """Measurement description blocks of type MEASURE_INFO."""

    block_headers: tuple[numpy.recarray[Any, Any], ...]
    """Data block headers of type BLOCK_HEADER."""

    blocks: tuple[DataBlock, ...]
    """Data blocks."""

    def __init__(
        self,
        file: str | os.PathLike[str] | IO[bytes],
        /,
        *,
        mode: Literal['r', 'r+'] | None = None,
        memmap: bool = False,
    ) -> None:
        super().__init__(file, mode=mode, memmap=memmap)
        try:
            self._init()
        except SdtFileError:
            self.close()
            raise
        except ValueError as exc:
            # truncated reads and undecodable text
            self.close()
            raise SdtFileError(str(exc)) from exc
        except BaseException:
            self.close()
            raise

    def _init(self) -> None:
        # read file header
        record_t = numpy.dtype((numpy.record, FILE_HEADER))
        self.header = self._read_array(0, 1, record_t, copy=True)[0]
        # sum of all 21 shorts in the 42-byte header equals 0x55AA
        chksum = int(
            numpy.frombuffer(self.header.tobytes(), '<u2').sum() & 0xFFFF
        )
        if (
            chksum != 0x55AA
            and self.header.chksum not in {0x55AA, 0xAA55}
            and self.header.header_valid != 0x5555
        ):
            msg = (
                'invalid SDT file header '
                f'(checksum=0x{chksum:x}!=0x55AA, '
                f'header_valid=0x{self.header.header_valid:x}!=0x5555)'
            )
            raise SdtFileError(msg)
        no_of_data_blocks = int(self.header.no_of_data_blocks)
        if no_of_data_blocks == 0x7FFF:
            no_of_data_blocks = int(self.header.reserved1)
        elif no_of_data_blocks < 0:
            msg = f'{no_of_data_blocks=} < 0'
            raise SdtFileError(msg)

        # read file info
        for name in ('info_offs', 'info_length', 'setup_offs'):
            if self.header[name] < 0:
                msg = f'{name}={self.header[name]} < 0'
                raise SdtFileError(msg)
        info = bytes(
            self._read_at(self.header.info_offs, self.header.info_length)
        ).decode('windows-1250', errors='replace')
        info = info.replace('\r\n', '\n')
        self.info = FileInfo(info)
        try:
            if self.info.id not in {
                '\x04SPC Setup & Data File\x04',
                '\x04SPC FCS Data File\x04',
                '\x04SPC DLL Data File\x04',
                '\x04SPC Setup Script File\x04',
                'SPC Setup & Data File',  # fallback for corrupted file IDs
            }:
                msg = f'{self.info.id!r} not supported'
                raise NotImplementedError(msg)
        except AttributeError as exc:
            msg = 'invalid SDT file info: missing ID'
            raise SdtFileError(msg) from exc

        # read setup block
        if self.header.setup_length:
            self.setup = SetupBlock(
                bytes(
                    self._read_at(
                        self.header.setup_offs, self.header.setup_length
                    )
                )
            )
        else:
            # SPC DLL data file contain no setup, only data
            self.setup = None

        # read measurement description blocks (not present in SET files)
        measure_info: list[numpy.recarray[Any, Any]] = []
        if (
            int(self.header.no_of_meas_desc_blocks) > 0
            and int(self.header.meas_desc_block_length) > 0
        ):
            dtype = record_dtype(
                MEASURE_INFO, int(self.header.meas_desc_block_length)
            )
            record_t = numpy.dtype((numpy.record, dtype))
            base_offs = int(self.header.meas_desc_block_offs)
            block_len = int(self.header.meas_desc_block_length)
            measure_info.extend(
                self._read_array(
                    base_offs + i * block_len, 1, record_t, copy=True
                )[0]
                for i in range(self.header.no_of_meas_desc_blocks)
            )
        self.measure_info = tuple(measure_info)

        rev = FileRevision(self.header.revision)
        # build record dtype once. numpy.dtype(list) is slow in the loop
        dtype = numpy.dtype(
            BLOCK_HEADER if rev.revision >= 15 else BLOCK_HEADER_OLD
        )
        block_header_t = numpy.dtype((numpy.record, dtype))

        blocks: list[DataBlock] = []
        block_headers: list[numpy.recarray[Any, Any]] = []

        offset = self.header.data_block_offs
        for index in range(no_of_data_blocks):
            # read data block header
            bh = self._read_array(offset, 1, block_header_t, copy=True)[0]
            block_headers.append(bh)
            # revision >= 15 extends data_offs and next_block_offs with a
            # 1-byte high field, giving 40-bit addressing for blocks > 4 GB
            if rev.revision >= 15:
                data_offset = int(bh.data_offs) | (int(bh.data_offs_ext) << 32)
                next_offset = int(bh.next_block_offs) | (
                    int(bh.next_block_offs_ext) << 32
                )
            else:
                data_offset = int(bh.data_offs)
                next_offset = int(bh.next_block_offs)
            meas_desc_block_no = int(bh.meas_desc_block_no)
            if not 0 <= meas_desc_block_no < len(self.measure_info):
                msg = (
                    f'{meas_desc_block_no=} out of range '
                    f'[0, {len(self.measure_info)})'
                )
                raise SdtFileError(msg)
            block = DataBlock(
                self,
                index,
                bh,
                self.measure_info[meas_desc_block_no],
                data_offset=data_offset,
                next_offset=next_offset,
            )
            blocks.append(block)
            offset = next_offset

        self.blocks = tuple(blocks)
        self.block_headers = tuple(block_headers)

    def block_measure_info(self, block: int, /) -> numpy.recarray[Any, Any]:
        """Return measure_info record for data block.

        Parameters:
            block: Block index.

        Returns:
            :
                Measurement description block of type MEASURE_INFO.

        Raises:
            IndexError: Block index is out of range.

        """
        if not 0 <= block < len(self.block_headers):
            msg = (
                f'block index {block} out of range '
                f'[0, {len(self.block_headers)})'
            )
            raise IndexError(msg)
        return self.measure_info[
            int(self.block_headers[block].meas_desc_block_no)
        ]

    @cached_property
    def data(self) -> Sequence[NDArray[Any]]:
        """Photon counts at each curve point.

        Data are read from file on each item access.
        Use :py:attr:`blocks` to query shapes without reading data.

        .. deprecated:: 2026.11.4
            Use :py:attr:`blocks` and :py:meth:`DataBlock.asarray` instead.

        """
        # TODO: enable deprecation warning once PhasorPy is updated
        # warnings.warn(
        #     (
        #         'SdtFile.data is deprecated and will be removed in a future '
        #         'release, use SdtFile.blocks[index].asarray() instead.'
        #     ),
        #     DeprecationWarning,
        #     stacklevel=2,
        # )
        return BlockArrays(self.blocks)

    @cached_property
    def times(self) -> list[NDArray[Any]]:
        """Time axes of last dimension for each data block.

        Bin indices are returned for blocks without known time axis.

        .. deprecated:: 2026.11.4
            Use :py:attr:`DataBlock.coords` instead.

        """
        # TODO: enable deprecation warning once PhasorPy is updated
        # warnings.warn(
        #     (
        #         'SdtFile.times is deprecated and will be removed in a '
        #         'future release. Use DataBlock.coords instead.'
        #     ),
        #     DeprecationWarning,
        #     stacklevel=2,
        # )
        times = []
        for block in self.blocks:
            coord = block.coords.get(block.dims[-1])
            if coord is None:
                coord = numpy.arange(block.shape[-1], dtype=numpy.float64)
            times.append(coord)
        return times

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}({self.name!r})'

    def __str__(self) -> str:
        return indent(
            repr(self),
            # os.path.normpath(os.path.normcase(self.filename)),
            FileRevision(self.header.revision),
            record_str('header', self.header),
            indent('info:', str.strip(self.info)),
            indent('setup:', self.setup),
            *(
                record_str(f'measure_info[{i}]', rec)
                for i, rec in enumerate(self.measure_info)
            ),
            *(
                indent(f'blocks[{i}]:', block)
                for i, block in enumerate(self.blocks)
            ),
        )


@final
class DataBlock:
    """Data block in SDT file.

    Data are read from file on demand by :py:meth:`DataBlock.asarray`.

    Parameters:
        parent:
            SDT file containing data block.
        index:
            Index of data block in file.
        header:
            Data block header of type BLOCK_HEADER.
        measure_info:
            Measurement description block of type MEASURE_INFO.
        data_offset:
            Byte offset of data in file.
        next_offset:
            Byte offset of next data block header in file.

    """

    parent: SdtFile
    """SDT file containing data block."""

    index: int
    """Index of data block in file."""

    header: numpy.recarray[Any, Any]
    """Data block header of type BLOCK_HEADER."""

    measure_info: numpy.recarray[Any, Any]
    """Measurement description block of type MEASURE_INFO."""

    type: BlockType
    """Data block type."""

    shape: tuple[int, ...]
    """Shape of data array."""

    dims: tuple[str, ...]
    """Character codes of data array dimensions.

    - ``'Y'``: image rows
    - ``'X'``: image columns
    - ``'H'``: TCSPC histogram bins
    - ``'T'``: lag or macro-time points of FCS and MCS curves
    - ``'R'``: routing channel rows
    - ``'C'``: routing channel columns
    - ``'Q'``: unspecified, for example, curves or flattened data

    """

    _data_offset: int
    _next_offset: int
    _dsize: int  # number of items in data block
    _shape: tuple[int, ...]  # shape before indexing with _key
    _key: tuple[int | slice, ...] | None  # crop padding or singleton dims

    def __init__(
        self,
        parent: SdtFile,
        index: int,
        header: numpy.recarray[Any, Any],
        measure_info: numpy.recarray[Any, Any],
        /,
        *,
        data_offset: int,
        next_offset: int,
    ) -> None:
        self.parent = parent
        self.index = index
        self.header = header
        self.measure_info = mi = measure_info
        self.type = bt = BlockType(header.block_type)
        self._data_offset = data_offset
        self._next_offset = next_offset

        dtype = bt.dtype
        block_length = int(header.block_length)
        dsize, remainder = divmod(block_length, dtype.itemsize)
        if remainder:
            logger().warning(
                f'{block_length=} is not a multiple of '
                f'item size {dtype.itemsize}; '
                f'ignoring {remainder} trailing bytes'
            )
        self._dsize = dsize

        # TODO: support more block types
        # the following works with DECAY, IMG, MCS, PAGE

        # assume adc_re is always present
        adc_re = int(mi.adc_re)
        # ensure adc_re is valid for calculations
        if adc_re == 0:
            # TODO: test this
            adc_re = 65536

        # the following fields may not be present
        try:
            scan_x = int(mi.scan_x)
            scan_y = int(mi.scan_y)
        except AttributeError:
            scan_x = 0
            scan_y = 0
        try:
            image_x = int(mi.image_x)
            image_y = int(mi.image_y)
        except AttributeError:
            image_x = 0
            image_y = 0

        try:
            scan_rx = int(mi.scan_rx)
            scan_ry = int(mi.scan_ry)
        except AttributeError:
            scan_rx = 0
            scan_ry = 0
        try:
            image_rx = int(mi.image_rx)
            image_ry = int(mi.image_ry)
        except AttributeError:
            image_rx = 0
            image_ry = 0

        try:
            mcs_points = int(mi.HISTInfo.mcs_points)
        except AttributeError:
            mcs_points = -1

        try:
            fcs_points = int(mi.FCSInfo.fcs_points)
        except AttributeError:
            fcs_points = -1

        # TODO: review how data are shaped for different block types
        shape: tuple[int, ...]
        key: tuple[int | slice, ...] | None = None
        dims: tuple[str, ...]
        if adc_re < 0:
            logger().warning(f'invalid {adc_re=}, keeping as 1D array')
            shape = (dsize,)
            dims = ('Q',)
        elif (
            bt.contents == 'FCS_BLOCK'
            and fcs_points > 0
            and dsize == 2 * fcs_points
        ):
            # lag times in us followed by correlation values
            shape = (2, fcs_points)
            key = (1,)
            dims = ('T',)
        elif (
            bt.contents == 'FCS_BLOCK'
            and fcs_points > 0
            and dsize % fcs_points == 0
        ):
            if dsize != fcs_points:
                shape = (dsize // fcs_points, fcs_points)
                dims = ('Q', 'T')
            else:
                shape = (dsize,)
                dims = ('T',)
        elif dsize == scan_x * scan_y * adc_re:
            shape = (scan_y, scan_x, adc_re)
            dims = ('Y', 'X', 'H')
        elif dsize == image_x * image_y * adc_re:
            shape = (image_y, image_x, adc_re)
            dims = ('Y', 'X', 'H')
        elif (
            padded_scan_shape := self._padded_image_shape(
                bt.contents, scan_x, scan_y, adc_re, dsize
            )
        ) is not None:
            shape = (*padded_scan_shape, adc_re)
            key = (slice(scan_y), slice(scan_x))
            dims = ('Y', 'X', 'H')
        elif (
            padded_image_shape := self._padded_image_shape(
                bt.contents, image_x, image_y, adc_re, dsize
            )
        ) is not None:
            shape = (*padded_image_shape, adc_re)
            key = (slice(image_y), slice(image_x))
            dims = ('Y', 'X', 'H')
        elif dsize == scan_x * scan_y * scan_rx * scan_ry * adc_re:
            shape = (scan_ry, scan_rx, scan_y, scan_x, adc_re)
            key, dims = self._squeeze_routing(scan_ry, scan_rx)
        elif dsize == image_x * image_y * image_rx * image_ry * adc_re:
            # TODO: test this
            shape = (image_ry, image_rx, image_y, image_x, adc_re)
            key, dims = self._squeeze_routing(image_ry, image_rx)
        elif mcs_points > 0 and dsize == mcs_points:
            shape = (dsize,)
            dims = ('T',)
        elif dsize % adc_re == 0:
            shape = (dsize // adc_re, adc_re)
            dims = ('Q', 'H')
        else:
            logger().warning(
                f'failed to reshape data with size={dsize} '
                f'and {adc_re=}, keeping as 1D array'
            )
            shape = (dsize,)
            dims = ('Q',)

        self._shape = shape
        self._key = key
        self.dims = dims
        if key is None:
            self.shape = shape
        else:
            # apply key to zero-size view to get shape without allocating
            self.shape = numpy.broadcast_to(
                numpy.empty((), numpy.bool_), shape
            )[key].shape

    @staticmethod
    def _padded_image_shape(
        contents: str,
        image_x: int,
        image_y: int,
        adc_re: int,
        dsize: int,
    ) -> tuple[int, int] | None:
        """Return padded image shape for power-of-two padded image data."""
        if (
            contents not in {'IMG_BLOCK', 'IMG_MCS_BLOCK', 'PAGE_BLOCK'}
            or image_x <= 0
            or image_y <= 0
            or dsize % adc_re != 0
        ):
            return None

        ncurves = dsize // adc_re
        image_pixels = image_x * image_y
        if ncurves <= image_pixels:
            return None

        # some files store image curves in power-of-two padded dimensions
        # try width-only, height-only, and both
        padded_x = 1 << (image_x - 1).bit_length()
        padded_y = 1 << (image_y - 1).bit_length()
        candidates = [
            shape
            for shape in {
                (image_y, padded_x),
                (padded_y, image_x),
                (padded_y, padded_x),
            }
            if shape[0] >= image_y
            and shape[1] >= image_x
            and ncurves == shape[0] * shape[1]
        ]
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            logger().warning(
                f'ambiguous padded image shape for '
                f'{image_y=} {image_x=} and {ncurves=}; '
                f'keeping fallback reshape'
            )
        return None

    @staticmethod
    def _squeeze_routing(
        ry: int, rx: int, /
    ) -> tuple[tuple[int | slice, ...] | None, tuple[str, ...]]:
        """Return key and dims removing singleton routing dimensions."""
        if ry == 1 and rx == 1:
            # TODO: test this
            return (0, 0), ('Y', 'X', 'H')
        if ry == 1:
            return (0,), ('C', 'Y', 'X', 'H')
        if rx == 1:
            # TODO: test this
            return (slice(None), 0), ('C', 'Y', 'X', 'H')
        return None, ('R', 'C', 'Y', 'X', 'H')

    @property
    def dtype(self) -> numpy.dtype[Any]:
        """Data type of data array."""
        return self.type.dtype

    @property
    def ndim(self) -> int:
        """Number of data array dimensions."""
        return len(self.shape)

    @property
    def size(self) -> int:
        """Number of elements in data array."""
        return int(numpy.prod(self.shape, dtype=numpy.int64))

    @property
    def nbytes(self) -> int:
        """Number of bytes in data array."""
        return self.size * self.dtype.itemsize

    @property
    def sizes(self) -> dict[str, int]:
        """Ordered map of dimension names to lengths."""
        return dict(zip(self.dims, self.shape, strict=True))

    @cached_property
    def coords(self) -> dict[str, NDArray[Any]]:
        """Map of dimension names to read-only coordinate arrays.

        Contains TCSPC micro-times in s for ``H`` dimensions of TCSPC blocks,
        lag times in s for ``T`` dimensions of FCS blocks, and macro-times
        in s for ``T`` dimensions of MCS blocks.
        Other dimensions have no coordinates.
        Lag times of FCS blocks are read from file.

        """
        dim = self.dims[-1]
        size = self.shape[-1]
        if self.contents == 'FCS_BLOCK' and self._key == (1,):
            data = numpy.zeros(self._dsize, self.dtype)
            self._load(data)
            coord = data[:size] * 1e-6
        else:
            step = 0.0
            if dim == 'H':
                step = self.tcspc_resolution or 0.0
            elif dim == 'T' and self.contents == 'MCS_BLOCK':
                with contextlib.suppress(AttributeError):
                    # interval time in ms
                    step = float(self.measure_info.HISTInfo.mcs_time) * 1e-3
            if not step > 0.0:
                return {}
            coord = numpy.arange(size, dtype=numpy.float64)
            coord *= step
        coord.flags.writeable = False
        return {dim: coord}

    @cached_property
    def tcspc_resolution(self) -> float | None:
        """Time resolution of TCSPC histogram bins in s.

        None if data block does not contain TCSPC histograms.

        """
        if self.dims[-1] != 'H' or self.contents not in {
            'DECAY_BLOCK',
            'PAGE_BLOCK',
            'IMG_BLOCK',
        }:
            return None
        mi = self.measure_info
        tac_r = float(mi.tac_r)
        tac_g = int(mi.tac_g)
        if tac_g <= 0 or not tac_r > 0.0:
            return None
        return tac_r / (tac_g * (int(mi.adc_re) or 65536))

    @cached_property
    def frequency(self) -> float | None:
        """Laser repetition frequency in Hz.

        Maximum sync rate measured during acquisition.
        None if not recorded or invalid.

        """
        try:
            rate = float(self.measure_info.StopInfo.max_sync_rate)
        except AttributeError:
            return None
        # not set (-1.0) or corrupted
        if not 1e3 <= rate <= 1e10:
            return None
        return rate

    @property
    def attrs(self) -> dict[str, Any]:
        """Selected metadata as dict."""
        mi = self.measure_info
        attrs: dict[str, Any] = {
            'index': self.index,
            'mode': self.type.mode,
            'contents': self.type.contents,
        }
        names = mi.dtype.names or ()
        for name in ('tac_r', 'tac_g', 'adc_re', 'col_t', 'pix_time'):
            if name in names:
                attrs[name] = mi[name].item()
        if self.tcspc_resolution is not None:
            attrs['tcspc_resolution'] = self.tcspc_resolution
        if self.frequency is not None:
            attrs['frequency'] = self.frequency
        return attrs

    @property
    def contents(self) -> str:
        """Data block contents, for example, ``'IMG_BLOCK'``."""
        return self.type.contents

    @property
    def compressed(self) -> bool:
        """Data block is compressed."""
        return self.type.compress

    def asarray(self) -> NDArray[Any]:
        """Return data block as NumPy array.

        Uncompressed, complete data blocks of memory-mapped files
        are returned as read-only views of the file.

        Raises:
            SdtFileError:
                Compressed data block is corrupted.
            ValueError:
                File is closed.
            ImportError:
                Neither imagecodecs nor lz4 are installed to decode
                LZ4-compressed data block.

        """
        parent = self.parent
        if parent.closed:
            msg = 'I/O operation on closed file'
            raise ValueError(msg)
        dtype = self.dtype
        dsize = self._dsize
        offset = self._data_offset
        if (
            parent.memmapped
            and not self.compressed
            and offset + dsize * dtype.itemsize <= parent.filesize
        ):
            data = parent._read_array(offset, dsize, dtype)  # noqa: SLF001
        else:
            data = numpy.zeros(dsize, dtype=dtype)
            self._load(data)
        data = data.reshape(self._shape)
        return data if self._key is None else data[self._key]

    def _load(self, data: NDArray[Any], /) -> int:
        """Read or decompress data block into flat array.

        Return number of bytes read.

        """
        parent = self.parent
        if parent.closed:
            msg = 'I/O operation on closed file'
            raise ValueError(msg)
        bt = self.type
        offset = self._data_offset
        if bt.compress:
            compressed_size = self._next_offset - offset
            if compressed_size <= 0 or self._next_offset > parent.filesize:
                # next_block_offs invalid: assume block extends to EOF
                compressed_size = parent.filesize - offset
            compressed = parent._read_at(  # noqa: SLF001
                offset, compressed_size
            )
            try:
                if bt.lz4:
                    n = lz4frame_decode(compressed, data)
                else:
                    n = zipfile_decode(compressed, data)
            except (
                zipfile.BadZipFile,
                zlib.error,
                IndexError,
                RuntimeError,
            ) as exc:
                # imagecodecs and lz4 raise RuntimeError subclasses
                msg = f'cannot decompress data block {self.index}: {exc}'
                raise SdtFileError(msg) from exc
            if n < data.nbytes:
                logger().error(
                    f'decompressed size {n} < {data.nbytes}; '
                    'padding with zeros'
                )
        else:
            # _read_into expects a flat uint8 buffer
            n = parent._read_into(  # noqa: SLF001
                offset, data.view(numpy.uint8)
            )
            if n < data.nbytes:
                logger().error(
                    f'data block size {n} < {data.nbytes}; padding with zeros'
                )
        return n

    def asxarray(self) -> DataArray:
        """Return data block as xarray DataArray."""
        from xarray import DataArray

        return DataArray(
            self.asarray(),
            coords=self.coords,
            dims=self.dims,
            attrs=self.attrs,
        )

    def __repr__(self) -> str:
        return (
            f'<{self.__class__.__name__} '
            f'{self.index} {self.contents} {self.shape} {self.dtype}>'
        )

    def __str__(self) -> str:
        return indent(
            repr(self),
            record_str('header', self.header),
            self.type,
            f'sizes: {self.sizes}',
        )


class BlockArrays(Sequence['NDArray[Any]']):
    """Read-only sequence reading data block arrays on item access."""

    __slots__ = ('_blocks',)

    _blocks: tuple[DataBlock, ...]

    def __init__(self, blocks: Sequence[DataBlock], /) -> None:
        self._blocks = tuple(blocks)

    def __len__(self) -> int:
        return len(self._blocks)

    @overload
    def __getitem__(self, key: int, /) -> NDArray[Any]: ...

    @overload
    def __getitem__(self, key: slice, /) -> list[NDArray[Any]]: ...

    def __getitem__(
        self, key: int | slice, /
    ) -> NDArray[Any] | list[NDArray[Any]]:
        if isinstance(key, slice):
            return [block.asarray() for block in self._blocks[key]]
        return self._blocks[key].asarray()

    def __repr__(self) -> str:
        return f'<{self.__class__.__name__} len={len(self._blocks)}>'


class MemoryReader(io.RawIOBase):
    """Seekable, read-only wrapper around bytes-like object (zero-copy).

    Unlike ``io.BytesIO``, no copy of the input buffer is made.
    Data is only copied in small chunks that callers read at a time.

    """

    __slots__ = ('_mv', '_pos')

    _mv: memoryview
    _pos: int

    def __init__(self, data: bytes | memoryview) -> None:
        self._mv = memoryview(data)
        self._pos = 0

    def read(self, n: int = -1) -> bytes:
        """Return bytes from memory view."""
        if n < 0:
            n = len(self._mv) - self._pos
        else:
            n = min(n, len(self._mv) - self._pos)
        out = bytes(self._mv[self._pos : self._pos + n])
        self._pos += n
        return out

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        """Read bytes into buffer and return number of bytes read."""
        n = min(len(b), len(self._mv) - self._pos)
        b[:n] = self._mv[self._pos : self._pos + n]
        self._pos += n
        return n

    def seek(self, pos: int, whence: int = os.SEEK_SET) -> int:
        """Move to new position in memory view."""
        size = len(self._mv)
        if whence == os.SEEK_SET:
            self._pos = pos
        elif whence == os.SEEK_CUR:
            self._pos += pos
        elif whence == os.SEEK_END:
            self._pos = size + pos
        self._pos = max(0, min(self._pos, size))
        return self._pos

    def tell(self) -> int:
        """Return current position in memory view."""
        return self._pos

    def readable(self) -> bool:
        """Return if memory view is readable."""
        return True

    def seekable(self) -> bool:
        """Return if memory view is seekable."""
        return True


class FileInfo(str):  # noqa: SLOT000
    """File info string and attributes.

    Info fields are exposed as lowercase attributes with spaces replaced
    by underscores. Names conflicting with ``str`` attributes are suffixed
    with an underscore, for example, ``title_``.

    Parameters:
        value: File content from FILE_HEADER info_offs and info_length.

    """

    id: str
    """Identification."""

    def __init__(self, value: str, /) -> None:
        str.__init__(self)
        if not value.startswith('*IDENTIFICATION') or not (
            value.strip().endswith('*END')
        ):
            msg = 'invalid SDT file info block'
            raise SdtFileError(msg)

        for line in value.splitlines()[1:-1]:
            try:
                key, val = line.split(':', 1)
            except ValueError:
                pass
            else:
                key = key.strip().lower().replace(' ', '_')
                if not key or key.startswith('_'):
                    continue
                if hasattr(str, key):
                    key += '_'
                setattr(self, key, val.strip())


class SetupBlock:
    """Setup block ascii and binary data.

    Parameters:
        value: File content from FILE_HEADER setup_offs and setup_length.

    """

    ascii: str
    """ASCII data."""

    binary: bytes
    """Binary data."""

    bh_bin_hdr: numpy.recarray[Any, Any] | None
    """BHBinHdr structure."""

    spc_bin_hdr: numpy.recarray[Any, Any] | None
    """SPCBinHdr structure."""

    _binary_offset: int
    """Offset of structures in binary."""

    def __init__(self, value: bytes, /) -> None:
        if not value.startswith(b'*SETUP') or not (
            value.strip().endswith(b'*END')
        ):
            msg = 'invalid SDT setup block'
            raise SdtFileError(msg)

        self.ascii = ''
        self.binary = b''
        self.bh_bin_hdr = None
        self.spc_bin_hdr = None
        self._binary_offset = 0

        i = value.find(b'BIN_PARA_BEGIN')
        if i >= 0:
            self.ascii = value[:i].decode('windows-1250', errors='replace')
            self.binary = value[i:]
        else:
            self.ascii = value.decode('windows-1250', errors='replace')

        if len(self.binary) >= 20:
            # skip 'BIN_PARA_BEGIN:\x00' and uint32 size of structures
            self._binary_offset = 20

            dtype1 = numpy.dtype(SETUP_BIN_HDR)
            if len(self.binary) >= 20 + dtype1.itemsize:
                rec = numpy.rec.fromstring(
                    # type: ignore[call-overload]
                    self.binary,
                    dtype=dtype1,
                    shape=1,
                    offset=self._binary_offset,
                    byteorder='<',
                )
                self.bh_bin_hdr = rec[0]

            dtype2 = numpy.dtype(SETUP_BIN_SPCHDR)
            if len(self.binary) >= 20 + dtype1.itemsize + dtype2.itemsize:
                rec = numpy.rec.fromstring(
                    # type: ignore[call-overload]
                    self.binary,
                    dtype=dtype2,
                    shape=1,
                    offset=self._binary_offset + dtype1.itemsize,
                    byteorder='<',
                )
                self.spc_bin_hdr = rec[0]

    def _read_record(
        self,
        record: numpy.recarray[Any, Any] | None,
        name: str,
        dtype: Record | Record1 | Record2,
        /,
        *,
        truncate: bool = True,
        warn: bool = False,
    ) -> numpy.recarray[Any, Any] | None:
        """Return record referenced in SETUP_BIN_SPCHDR/EXT."""
        try:
            if (
                record is None
                or record[name + '_offs'] == 0
                or record[name + '_size'] == 0
            ):
                return None
        except ValueError:
            # no field of name
            return None

        try:
            number: int | None = int(record[name + '_number'])
        except ValueError:
            # no _number field, return single record
            number = None

        size = int(record[name + '_size'])
        if truncate:
            dtype_ = record_dtype(dtype, size)
        else:
            dtype_ = numpy.dtype(dtype)
            if dtype_.itemsize != size:
                if warn:
                    logger().warning(
                        f'{name}_size={size} does not match '
                        f'structure size={dtype_.itemsize}'
                    )
                return None

        records = numpy.rec.fromstring(  # type: ignore[call-overload]
            self.binary,
            dtype=dtype_,
            shape=1 if number is None else number,
            offset=self._binary_offset + record[name + '_offs'],
            byteorder='<',
        )
        if number is None:
            return records[0]  # type: ignore[no-any-return]
        return records  # type: ignore[no-any-return]

    @property
    def spc_bin_hdr_ext(self) -> numpy.recarray[Any, Any] | None:
        """SPCBinHdrExt structure."""
        return self._read_record(
            self.spc_bin_hdr, 'binhdrext', SETUP_BIN_SPCHDREXT
        )

    @property
    def gvd_param(self) -> numpy.recarray[Any, Any] | None:
        """GVDParam structure."""
        # TODO: support GVD_size variants (110, 86, 84, 64 bytes)
        return self._read_record(
            self.spc_bin_hdr, 'GVD', SETUP_BIN_GVDPARAM, truncate=False
        )

    # TODO: parse more binary data structures here

    def __repr__(self) -> str:
        return f'<{self.__class__.__name__}>'

    def __str__(self) -> str:
        if not self.binary:
            return self.ascii
        return '\n'.join(
            (
                # repr(self),
                record_str('bh_bin_hdr', self.bh_bin_hdr),
                record_str('spc_bin_hdr', self.spc_bin_hdr),
                record_str('spc_bin_hdr_ext', self.spc_bin_hdr_ext),
                record_str('gvd_param', self.gvd_param),
                indent('ascii:', self.ascii),
            )
        )


class BlockNo:
    """BLOCK_HEADER.lblock_no field.

    Parameters:
        value: Value of BLOCK_HEADER.lblock_no.

    """

    __slots__ = ('block', 'module')

    block: int
    """Block/channel number (bits 0-7)."""

    module: int
    """Module number (bits 24-25)."""

    def __init__(self, value: int, /) -> None:
        self.module = (value >> 24) & 0x3
        self.block = value & 0xFF

    def __repr__(self) -> str:
        return (
            f'{self.__class__.__name__}'
            f'(module={self.module}, block={self.block})'
        )


class BlockType:
    """BLOCK_HEADER.block_type field.

    Parameters:
        value: Value of BLOCK_HEADER.block_type.

    """

    __slots__ = ('coincidence', 'compress', 'contents', 'dtype', 'lz4', 'mode')

    coincidence: bool
    """Data is coincidence data."""

    compress: bool
    """Data is compressed."""

    contents: str
    """Data block contents, for example, ``'IMG_BLOCK'`` (BLOCK_CONTENT)."""

    dtype: numpy.dtype[Any]
    """Data type of data block elements (BLOCK_DTYPE)."""

    lz4: bool
    """Data is compressed with LZ4."""

    mode: str
    """Mode of data block creation, for example, ``'MEAS_DATA'``."""

    def __init__(self, value: int, /) -> None:
        value = int(value)
        self.mode = BLOCK_CREATION.get(value & 0xF, 'UNKNOWN')
        self.contents = BLOCK_CONTENT.get(value & 0xF0, 'UNKNOWN_BLOCK')
        self.dtype = BLOCK_DTYPE.get(value & 0xF00, numpy.dtype('<u2'))
        self.coincidence = bool(value & 0x2000)  # bit 13
        self.lz4 = bool(value & 0x4000)  # bit 14
        self.compress = bool(value & 0x5000)  # bit 12 (ZIP) or bit 14

    def __repr__(self) -> str:
        return f'<{self.__class__.__name__} {self.mode} {self.contents}>'

    def __str__(self) -> str:
        return indent(
            repr(self),
            # f'mode: {self.mode}',
            # f'contents: {self.contents}',
            f'dtype: {self.dtype}',
            f'compress: {self.compress}',
            f'lz4: {self.lz4}',
            f'coincidence: {self.coincidence}',
        )


class FileRevision:
    """FILE_HEADER.revision fields.

    Parameters:
        value: Value of FILE_HEADER.revision.

    """

    __slots__ = ('module', 'revision', 'subtype')

    module: str
    """BH module type."""

    revision: int
    """Software revision."""

    subtype: str
    """BH module subtype."""

    def __init__(self, value: int, /) -> None:
        value = int(value)
        self.revision = value & 0b1111
        if self.revision >= 14:
            module_code = (value & 0xFFF0) >> 4
            self.subtype = 'None'
        else:
            module_code = (value & 0xFF0) >> 4
            self.subtype = {
                0x0: 'None',
                0x1: 'SPC-150NX-12',
            }.get(value >> 12, 'Unknown')
        self.module = MODULE_CODES.get(module_code, 'Unknown')

    def __repr__(self) -> str:
        subtype = '' if self.subtype == 'None' else f' {self.subtype!r}'
        return (
            f'<{self.__class__.__name__} '
            f'{self.module!r}{subtype} rev {self.revision}>'
        )


FILE_HEADER: Record = [
    ('revision', 'i2'),
    ('info_offs', 'i4'),
    ('info_length', 'i2'),
    ('setup_offs', 'i4'),
    ('setup_length', 'u2'),
    ('data_block_offs', 'i4'),
    ('no_of_data_blocks', 'i2'),
    ('data_block_length', 'u4'),
    ('meas_desc_block_offs', 'i4'),
    ('no_of_meas_desc_blocks', 'i2'),
    ('meas_desc_block_length', 'i2'),
    ('header_valid', 'u2'),
    ('reserved1', 'u4'),
    ('reserved2', 'u2'),
    ('chksum', 'u2'),
]
"""bhfile_header structure."""


SETUP_BIN_HDR: Record = [
    ('soft_rev', 'u4'),
    ('para_length', 'u4'),
    ('file_rev', 'f4'),
    ('reserved2', 'u2'),
]
"""BHBinHdr structure."""


SETUP_BIN_SPCHDR: Record = [
    ('FCS_old_offs', 'u4'),
    ('FCS_old_size', 'u4'),
    ('gr1_offs', 'u4'),
    ('gr1_size', 'u4'),
    ('FCS_offs', 'u4'),
    ('FCS_size', 'u4'),
    ('FIDA_offs', 'u4'),
    ('FIDA_size', 'u4'),
    ('FILDA_offs', 'u4'),
    ('FILDA_size', 'u4'),
    ('gr2_offs', 'u4'),
    ('gr_no', 'u2'),
    ('hst_no', 'u2'),
    ('hst_offs', 'u4'),
    ('GVD_offs', 'u4'),
    ('GVD_size', 'u2'),
    ('FIT_offs', 'u2'),
    ('FIT_size', 'u2'),
    ('extdev_offs', 'u2'),
    ('extdev_size', 'u2'),
    ('binhdrext_offs', 'u4'),
    ('binhdrext_size', 'u2'),
]
"""SPCBinHdr structure."""


SETUP_BIN_SPCHDREXT: Record = [
    ('MCS_img_offs', 'u4'),
    ('MCS_img_size', 'u4'),
    ('mom_no', 'u2'),
    ('MOM_size', 'u2'),
    ('mom_offs', 'u4'),
    ('syspar_ext_offs', 'u4'),
    ('syspar_ext_size', 'u4'),
    ('mosaic_offs', 'u4'),
    ('mosaic_size', 'u4'),
    ('WF_img_offs', 'u4'),
    ('WF_img_size', 'u2'),
    ('WndLayout_offs', 'u4'),
    ('WndLayout_size', 'u2'),
    ('trpar_ext_offs', 'u4'),
    ('trpar_ext_size', 'u2'),
    ('CorPar_offs', 'u4'),
    ('CorPar_size', 'u2'),
    ('CorPar_number', 'u2'),
    ('LifeTrPar_offs', 'u4'),
    ('LifeTrPar_size', 'u2'),
    ('LifeTrPar_number', 'u2'),
    ('HST3DPar_offs', 'u4'),
    ('HST3DPar_size', 'u2'),
    ('HST3DPar_number', 'u2'),
    ('dcc_ext_offs', 'u4'),
    ('dcc_ext_size', 'u2'),
    ('extension', 'S162'),
]
"""SPCBinHdrExt structure.

Extension of SPCBinHdr.
"""


SETUP_BIN_BHPANELATTR: Record = [
    ('top', 'i4'),
    ('left', 'i4'),
    ('height', 'i4'),
    ('width', 'i4'),
    ('flag', 'i4'),
]
"""BHPanelAttr structure."""

SETUP_BIN_BHPANELDATA: Record1 = [
    ('status', 'i4'),
    ('left', 'i4'),
    ('data', SETUP_BIN_BHPANELATTR),
]
"""BHPanelData structure."""

SETUP_BIN_GVDDATA: Record = [
    ('active', 'i2'),
    ('frame_size', 'u2'),
    ('lasers_active', 'i2'),
    ('multiplex', 'u2'),
    ('limit_scan', 'i2'),
    ('frame_counter', 'u2'),
    ('scan_polarity', 'u2'),
    ('scan_type', 'i2'),
    ('line_time', 'f4'),
    ('zoom_factor', 'f4'),
    ('offset_x', 'f4'),
    ('offset_y', 'f4'),
    ('park_offs_x', 'f4'),
    ('park_offs_y', 'f4'),
    ('l1_power', 'f4'),
    ('l2_power', 'f4'),
    ('rect_zoom_x', 'f4'),
    ('rect_zoom_y', 'f4'),
    ('scan_rate', 'i2'),
    ('park_center', 'i2'),
    ('scan_trigger', 'i2'),
    ('control2', 'u2'),
    ('l3_power', 'f4'),
    ('l4_power', 'f4'),
    ('multiplex2', 'u2'),
    ('multiplex3', 'u2'),
    ('lasers_active1_4', 'u2'),
    ('point_type', 'u2'),
    ('point_time_resol', 'f4'),
    ('point_time', 'f4'),
    ('pt_multiplex1', 'u2'),
    ('pt_multiplex2', 'u2'),
    ('pt_multiplex3', 'u2'),
    ('pt_multiplex4', 'u2'),
    ('control3', 'u2'),
    ('reserve', 'S62'),
]
"""GVDData structure.

Definitions for GVD-120/140 module.
"""


SETUP_BIN_GVDPARAM: Record1 = [
    ('active', 'i4'),
    ('dcs_and_beam_blank', 'u4'),
    ('gvd_data', SETUP_BIN_GVDDATA),
    ('DAC_per_step', 'u2'),
    ('line_pulse_shift', 'i2'),
    ('pnl_attr', SETUP_BIN_BHPANELATTR),
    ('point_time_unit', 'i2'),
    ('lock_time', 'i2'),
    ('MP_PL_multiplex', '4u2'),
    ('SP_FL_multiplex', '4u2'),
    ('SP_PL_multiplex', 'u2'),
    ('reserve', 'S42'),
]
"""GVDParam structure."""


MEASURE_STOP_INFO: Record = [
    ('status', 'u2'),
    ('flags', 'u2'),
    ('stop_time', 'f4'),
    ('cur_step', 'i4'),
    ('cur_cycle', 'i4'),
    ('cur_page', 'i4'),
    ('min_sync_rate', 'f4'),
    ('min_cfd_rate', 'f4'),
    ('min_tac_rate', 'f4'),
    ('min_adc_rate', 'f4'),
    ('max_sync_rate', 'f4'),
    ('max_cfd_rate', 'f4'),
    ('max_tac_rate', 'f4'),
    ('max_adc_rate', 'f4'),
    ('stop_info_extension_used', 'i1'),
    ('reserved1', 'S3'),
    ('reserved2', 'f4'),
]
"""MeasStopInfo structure.

Info collected when measurement finished.
"""


MEASURE_STOP_INFO_EXT: Record = [
    ('min_ch4_rate', 'f4'),
    ('max_ch4_rate', 'f4'),
    ('min_ch5_rate', 'f4'),
    ('max_ch5_rate', 'f4'),
    ('reserve', '8f4'),
]
"""MeasStopInfoExt structure.

Extension of MeasStopInfo for additional rate info for SPC-QC-x06 module.
"""


MEASURE_FCS_INFO: Record = [
    ('chan', 'u2'),
    ('fcs_decay_calc', 'u2'),
    ('mt_resol', 'u4'),
    ('cortime', 'f4'),
    ('calc_photons', 'u4'),
    ('fcs_points', 'i4'),
    ('end_time', 'f4'),
    ('overruns', 'u2'),
    ('fcs_type', 'u2'),
    ('cross_chan', 'u2'),
    ('mod', 'u2'),
    ('cross_mod', 'u2'),
    ('cross_mt_resol', 'u4'),
]
"""MeasFCSInfo structure.

Info collected when FIFO measurement finished.
"""


HIST_INFO: Record = [
    ('fida_time', 'f4'),
    ('filda_time', 'f4'),
    ('fida_points', 'i4'),
    ('filda_points', 'i4'),
    ('mcs_time', 'f4'),
    ('mcs_points', 'i4'),
    ('cross_calc_phot', 'u4'),
    ('mcsta_points', 'u2'),
    ('mcsta_flags', 'u2'),
    ('mcsta_tpp', 'u4'),
    ('calc_markers', 'u4'),
    ('fcs_calc_phot', 'u4'),
    ('reserved3', 'u4'),
]
"""MeasHISTInfo structure.

Extension of MeasFCSInfo for histograms.
"""


HIST_INFO_EXT: Record = [
    ('first_frame_time', 'f4'),
    ('frame_time', 'f4'),
    ('line_time', 'f4'),
    ('pixel_time', 'f4'),
    ('scan_type', 'i2'),
    ('skip_2nd_line_clk', 'i2'),
    ('right_border', 'u4'),
    ('info', 'S40'),
]
"""MeasHISTInfoExt structure.

Extension of MeasHISTInfo for additional histograms info.
"""


MEASURE_INFO_EXT: Record1 = [
    ('DCU_in_use', 'u4'),
    ('dcu_ser_no', '4S16'),
    ('scope_name', 'S32'),
    ('lens_name', 'S64'),
    ('SIS_in_use', 'u4'),
    ('sis_ser_no', '4S16'),
    ('gvd_ser_no', 'S16'),
    ('zoom_factor', 'f4'),
    ('FOV_at_zoom_1', 'f4'),
    ('scope_connected', 'i2'),
    ('lens_magnifier', 'f4'),
    ('image_size', 'f4'),
    ('tdc_offset', '4f4'),
    ('tdc_control', 'u4'),
    ('scale_bar', 'u1'),
    ('tdc_offset106', '2f4'),
    ('cfd_th5_tdc', 'f4'),
    ('cfd_th6_tdc', 'f4'),
    ('cfd_zc5_tdc', 'f4'),
    ('cfd_zc6_tdc', 'f4'),
    ('StopInfoExt', MEASURE_STOP_INFO_EXT),
    ('mwl_ser_no', 'S32'),
    ('mwl_grating', 'i4'),
    ('mwl_wav', 'f4'),
    ('reserve', 'S1137'),
]
"""MeasInfoExt structure.

Extension of MeasureInfo for additional info.
"""


MEASURE_INFO: Record2 = [
    ('time', 'S9'),
    ('date', 'S11'),
    ('mod_ser_no', 'S16'),
    ('meas_mode', 'i2'),
    ('cfd_ll', 'f4'),
    ('cfd_lh', 'f4'),
    ('cfd_zc', 'f4'),
    ('cfd_hf', 'f4'),
    ('syn_zc', 'f4'),
    ('syn_fd', 'i2'),
    ('syn_hf', 'f4'),
    ('tac_r', 'f4'),
    ('tac_g', 'i2'),
    ('tac_of', 'f4'),
    ('tac_ll', 'f4'),
    ('tac_lh', 'f4'),
    ('adc_re', 'i2'),
    ('eal_de', 'i2'),
    ('ncx', 'i2'),
    ('ncy', 'i2'),
    ('page', 'u2'),
    ('col_t', 'f4'),
    ('rep_t', 'f4'),
    ('stopt', 'i2'),
    ('overfl', 'u1'),
    ('use_motor', 'i2'),
    ('steps', 'u2'),
    ('offset', 'f4'),
    ('dither', 'i2'),
    ('incr', 'i2'),
    ('mem_bank', 'i2'),
    ('mod_type', 'S16'),
    ('syn_th', 'f4'),
    ('dead_time_comp', 'i2'),
    ('polarity_l', 'i2'),
    ('polarity_f', 'i2'),
    ('polarity_p', 'i2'),
    ('linediv', 'i2'),
    ('accumulate', 'i2'),
    ('flbck_y', 'i4'),
    ('flbck_x', 'i4'),
    ('bord_u', 'i4'),
    ('bord_l', 'i4'),
    ('pix_time', 'f4'),
    ('pix_clk', 'i2'),
    ('trigger', 'i2'),
    ('scan_x', 'i4'),
    ('scan_y', 'i4'),
    ('scan_rx', 'i4'),
    ('scan_ry', 'i4'),
    ('fifo_typ', 'i2'),
    ('epx_div', 'i4'),
    ('mod_type_code', 'u2'),
    ('mod_fpga_ver', 'u2'),
    ('overflow_corr_factor', 'f4'),
    ('adc_zoom', 'i4'),
    ('cycles', 'i4'),
    ('StopInfo', MEASURE_STOP_INFO),
    ('FCSInfo', MEASURE_FCS_INFO),
    ('image_x', 'i4'),
    ('image_y', 'i4'),
    ('image_rx', 'i4'),
    ('image_ry', 'i4'),
    ('xy_gain', 'i2'),
    ('dig_flags', 'i2'),
    ('adc_de', 'i2'),
    ('det_type', 'i2'),
    ('x_axis', 'i2'),
    ('HISTInfo', HIST_INFO),
    ('HISTInfoExt', HIST_INFO_EXT),
    ('sync_delay', 'f4'),
    ('sdel_ser_no', 'u2'),
    ('sdel_input', 'i1'),
    ('mosaic_ctrl', 'i1'),
    ('mosaic_x', 'u1'),
    ('mosaic_y', 'u1'),
    ('frames_per_el', 'i2'),
    ('chan_per_el', 'i2'),
    ('mosaic_cycles_done', 'i4'),
    ('mla_ser_no', 'u2'),
    ('DCC_in_use', 'u1'),
    ('dcc_ser_no', 'S12'),
    ('TiSaLas_status', 'u2'),
    ('TiSaLas_wav', 'u2'),
    ('AOM_status', 'u1'),
    ('AOM_power', 'u1'),
    ('ddg_ser_no', 'S8'),
    ('prior_ser_no', 'i4'),
    ('mosaic_x_hi', 'u1'),
    ('mosaic_y_hi', 'u1'),
    ('reserve', 'S11'),
    ('extension_used', 'u1'),
    ('minfo_ext', MEASURE_INFO_EXT),
]
"""MeasureInfo structure."""


BLOCK_HEADER_OLD: Record = [
    ('block_no', 'i2'),
    ('data_offs', 'i4'),
    ('next_block_offs', 'i4'),
    ('block_type', 'u2'),
    ('meas_desc_block_no', 'i2'),
    ('lblock_no', 'u4'),
    ('block_length', 'u4'),
]
"""BHFileBlockHeader structure for revision < 15."""


BLOCK_HEADER: Record = [
    ('data_offs_ext', 'u1'),
    ('next_block_offs_ext', 'u1'),
    ('data_offs', 'u4'),
    ('next_block_offs', 'u4'),
    ('block_type', 'u2'),
    ('meas_desc_block_no', 'i2'),
    ('lblock_no', 'u4'),
    ('block_length', 'u4'),
]
"""BHFileBlockHeader structure for revision >= 15."""


# Mode of creation
BLOCK_CREATION: dict[int, str] = {
    0: 'NOT_USED',
    1: 'MEAS_DATA',
    2: 'FLOW_DATA',
    3: 'MEAS_DATA_FROM_FILE',
    4: 'CALC_DATA',
    5: 'SIM_DATA',
    8: 'FIFO_DATA',
    9: 'FIFO_DATA_FROM_FILE',
    10: 'MOM_DATA',
    11: 'MOM_DATA_FROM_FILE',
}

BLOCK_CONTENT: dict[int, str] = {
    0x0: 'DECAY_BLOCK',
    0x10: 'PAGE_BLOCK',
    0x20: 'FCS_BLOCK',
    0x30: 'FIDA_BLOCK',
    0x40: 'FILDA_BLOCK',
    0x50: 'MCS_BLOCK',
    0x60: 'IMG_BLOCK',
    0x70: 'MCSTA_BLOCK',
    0x80: 'IMG_MCS_BLOCK',
    0x90: 'MOM_BLOCK',
    0xA0: 'IMG_INT_BLOCK',
    0xB0: 'IMG_WF_BLOCK',
    0xC0: 'IMG_LIFE_BLOCK',
}

# Data type
BLOCK_DTYPE: dict[int, numpy.dtype[Any]] = {
    0x000: numpy.dtype('<u2'),
    0x100: numpy.dtype('<u4'),
    0x200: numpy.dtype('<f8'),
}

# Module codes for SPC-xxx modules
MODULE_CODES: dict[int, str] = {
    0x20: 'SPC-130',
    0x21: 'SPC-600',
    0x22: 'SPC-630',
    0x23: 'SPC-700',
    0x24: 'SPC-730',
    0x25: 'SPC-830',
    0x26: 'SPC-140',
    0x27: 'SPC-930',
    0x28: 'SPC-150',
    0x29: 'DPC-230',
    0x2A: 'SPC-130EM',
    0x2B: 'SPC-160',
    0x2E: 'SPC-150N',
    0x80: 'SPC-150NX',
    0x81: 'SPC-160X',
    0x82: 'SPC-160PCIE',
    0x83: 'SPC-130EMN',
    0x84: 'SPC-180N',
    0x85: 'SPC-180NX',
    0x86: 'SPC-180NXX',
    0x87: 'SPC-180N-USB',
    0x88: 'SPC-130IN',
    0x89: 'SPC-130INX',
    0x8A: 'SPC-130INXX',
    0x8B: 'SPC-QC-104',
    0x8C: 'SPC-QC-004',
    0x8D: 'SPC-QC-106',
    0x8E: 'SPC-QC-006',
}

HEADER_VALID: dict[int, bool] = {0x1111: False, 0x5555: True}

INFO_IDS: dict[str, str] = {
    '\x04SPC Setup Script File\x04': 'Setup script mode: setup only',
    '\x04SPC Setup & Data File\x04': 'Normal mode: setup + data',
    '\x04SPC DLL Data File\x04': 'DLL created: no setup, only data',
    '\x04SPC Flow Data File\x04': 'Continuous Flow mode: no setup, only data',
    '\x04SPC FCS Data File\x04': (
        'FIFO mode: setup, data blocks = Decay, FCS, FIDA, FILDA & MCS '
        'curves for each used routing channel'
    ),
}


def sdtwrite(
    file: str | os.PathLike[str] | IO[bytes],
    data: ArrayLike,
    /,
    tac_r: float,
    *,
    tac_g: int = 1,
    col_t: float | None = None,
    pix_time: float | None = None,
    image_size: float | None = None,
    mod_type: str | None = None,
    timestamp: datetime.datetime | None = None,
    title: str | None = None,
    contents: str | None = None,
    compress: bool | None = None,
    meas_mode: Literal['scan', 'image'] | None = None,
    mode: Literal['w', 'wb', 'x', 'xb'] | None = None,
) -> None:
    """Write photon-count histogram image to SDT file.

    Parameters:
        file:
            File name or writable binary stream.
        data:
            TCSPC histogram image of shape ``(scan_y, scan_x, adc_re)``.
            The dtype must be unsigned integer of at most 32 bits.
            Data are stored as ``uint16`` or ``uint32``.
            Image dimensions are zero-padded to the next power of two
            in file. The reader crops the padding.
        tac_r:
            TAC range in s, positive and finite.
            Sets ``MeasureInfo.tac_r``.
            Represents the full TCSPC acquisition window, typically equal to
            the laser sync period (inverse of the repetition rate).
            Bin width = ``tac_r / (tac_g * adc_re)``.
        tac_g:
            TAC gain, integer in range [1, 15].
            Sets ``MeasureInfo.tac_g``.
        col_t:
            Total collection time in s.
            Sets ``MeasureInfo.col_t``.
            Defaults to ``pix_time * scan_x * scan_y`` when ``pix_time`` is
            given, otherwise 0.
        pix_time:
            Pixel dwell time in s.
            Sets ``MeasureInfo.pix_time`` and ``MeasHISTInfoExt.pixel_time``.
        image_size:
            Physical image field of view in micrometers.
            Sets ``MeasureInfoExt.image_size``.
            Ignored with a warning if ``meas_mode`` is ``'image'``.
        mod_type:
            BH module type string, for example ``'SPC-150'``.
            Sets ``MeasureInfo.mod_type`` and encodes the module code in
            ``FILE_HEADER.revision``.
            Unknown module types are encoded as SPC-150 with a warning.
        timestamp:
            Measurement date and time.
            Sets ``MeasureInfo.time`` and ``MeasureInfo.date``.
            Defaults to the current UTC time.
        title:
            Text written to ``Title`` line of ``*IDENTIFICATION`` block.
            Only the first line is written.
            Characters not encodable in windows-1250 are replaced.
        contents:
            Text written to ``Contents`` line of ``*IDENTIFICATION`` block.
            Only the first line is written.
            Characters not encodable in windows-1250 are replaced.
        compress:
            Compress data block with ZIP (deflate).
            Defaults to False.
        meas_mode:
            Acquisition mode.
            ``'scan'`` writes "SPC Setup & Data File" using ``PAGE_BLOCK``.
            ``'image'`` writes "SPC FCS Data File" using ``IMG_BLOCK``.
            Defaults to ``'scan'``.
        mode:
            File open mode.
            Defaults to ``'wb'`` (overwrite).
            Use ``'xb'`` to raise ``FileExistsError`` if the file exists.

    """
    data = numpy.asarray(data)
    if data.ndim != 3:
        msg = f'data must be 3-D, got {data.ndim}-D'
        raise ValueError(msg)
    if not numpy.issubdtype(data.dtype, numpy.unsignedinteger):
        msg = f'data dtype must be unsigned integer, got {data.dtype}'
        raise ValueError(msg)
    if data.dtype.itemsize <= 2:
        block_dtype = 0x000
        data = numpy.ascontiguousarray(data, dtype='<u2')
    elif data.dtype.itemsize == 4:
        block_dtype = 0x100
        data = numpy.ascontiguousarray(data, dtype='<u4')
    else:
        msg = f'{data.dtype=} not supported; use uint16 or uint32'
        raise ValueError(msg)

    scan_y, scan_x, adc_re = data.shape

    if adc_re < 1 or (adc_re > 32767 and adc_re != 65536):
        msg = f'{adc_re=} must be in range [1, 32767] or exactly 65536'
        raise ValueError(msg)

    orig_x = scan_x
    orig_y = scan_y

    # pad dimensions to next power of two when needed
    # padded dims are stored in scan_x/scan_y or image_x/image_y
    padded_x = (
        1 << (scan_x - 1).bit_length() if scan_x & (scan_x - 1) else scan_x
    )
    padded_y = (
        1 << (scan_y - 1).bit_length() if scan_y & (scan_y - 1) else scan_y
    )
    if padded_x != scan_x or padded_y != scan_y:
        pad = numpy.zeros((padded_y, padded_x, adc_re), dtype=data.dtype)
        pad[:orig_y, :orig_x, :] = data
        data = pad

    if col_t is None:
        col_t = 0.0
        if pix_time is not None:
            col_t = float(pix_time) * orig_x * orig_y

    tac_r = float(tac_r)
    if not 0.0 < tac_r < math.inf:
        msg = f'{tac_r=} must be positive and finite'
        raise ValueError(msg)

    tac_g = int(tac_g)
    if not 1 <= tac_g <= 15:
        msg = f'{tac_g=} out of range [1, 15]'
        raise ValueError(msg)

    if mod_type is None:
        mod_type = 'SPC-150'

    if title is not None:
        title = (title.splitlines() or [''])[0].strip()
    title = title or 'Created by sdtfile.py'

    if contents is not None:
        contents = (contents.splitlines() or [''])[0].strip()
    contents = contents or 'Unknown'

    if timestamp is None:
        timestamp = datetime.datetime.now(tz=datetime.UTC)
    date_str = timestamp.strftime('%Y-%m-%d')
    time_str = timestamp.strftime('%H:%M:%S')

    soft_rev = 992

    # *IDENTIFICATION file info block
    if meas_mode is None:
        meas_mode = 'scan'
    if meas_mode not in {'scan', 'image'}:
        msg = f'{meas_mode=!r} not in {{"scan", "image"}}'
        raise ValueError(msg)
    if meas_mode == 'scan':
        info_id = '\x04SPC Setup & Data File\x04'
        info_ver = f'1  {soft_rev} M 2.00'
    else:
        info_id = '\x04SPC FCS Data File\x04'
        info_ver = f'3  {soft_rev} M'
    info_bytes = '\r\n'.join(
        (
            '*IDENTIFICATION',
            f'  ID        : {info_id}',
            f'  Title     : {title}',
            f'  Version   : {info_ver}',
            f'  Revision  : {(adc_re - 1).bit_length()} bits ADC',
            f'  Date      : {date_str}',
            f'  Time      : {time_str}',
            '  Author    : Unknown',
            '  Company   : Unknown',
            f'  Contents  : {contents}',
            '*END',
            '',
            '',
        )
    ).encode('windows-1250', errors='replace')

    # Setup block: minimal ASCII + BHBinHdr + SPCBinHdr
    bh_hdr = numpy.zeros(1, dtype=numpy.dtype(SETUP_BIN_HDR))
    bh_hdr['soft_rev'] = soft_rev
    bh_hdr['file_rev'] = 2.0
    spc_hdr = numpy.zeros(1, dtype=numpy.dtype(SETUP_BIN_SPCHDR))
    bin_structs = bh_hdr.tobytes() + spc_hdr.tobytes()
    if meas_mode == 'scan':
        setup_ascii = b''
    else:
        setup_ascii = (
            # for Bio-Formats
            f'  #SP [SP_IMG_X,I,{padded_x}]\r\n'
            f'  #SP [SP_IMG_Y,I,{padded_y}]\r\n'
        ).encode('windows-1250')
    setup_bytes = b''.join(
        (
            b'*SETUP\r\n',
            setup_ascii,
            b'*END\r\n\r\n',
            b'BIN_PARA_BEGIN:\x00',
            struct.pack('<I', len(bin_structs)),
            bin_structs,
            b'\r\n*END\r\n\r\n',
        )
    )

    module_code = {v: k for k, v in MODULE_CODES.items()}.get(mod_type)
    if module_code is None:
        warnings.warn(
            f'unknown {mod_type=!r}, encoding module code of SPC-150',
            UserWarning,
            stacklevel=2,
        )
        module_code = 0x28
    file_revision = (module_code << 4) | 15

    # MeasureInfo block
    mi = numpy.zeros(1, dtype=numpy.dtype(MEASURE_INFO))
    mi['time'] = time_str.encode('ascii')
    mi['date'] = date_str.encode('ascii')
    mi['mod_type'] = mod_type.encode('ascii')[:16]
    mi['adc_re'] = 0 if adc_re == 65536 else adc_re
    mi['tac_r'] = tac_r
    mi['tac_g'] = tac_g
    mi['col_t'] = col_t
    mi['page'] = 1
    if meas_mode == 'scan':
        mi['meas_mode'] = 9
        mi['ncx'] = orig_x
        mi['ncy'] = orig_y
        mi['scan_x'] = orig_x
        mi['scan_y'] = orig_y
        mi['scan_rx'] = 1
        mi['scan_ry'] = 1
    else:
        mi['meas_mode'] = 13
        mi['ncx'] = 1
        mi['ncy'] = 1
        mi['stopt'] = 1  # stopped by command
        mi['steps'] = 1
        mi['cycles'] = 1
        # mi['polarity_l'] = 1  # line marker: rising edge
        # mi['polarity_f'] = 1  # frame marker: rising edge
        # mi['polarity_p'] = 1  # pixel marker: rising edge
        mi['image_x'] = orig_x
        mi['image_y'] = orig_y
        mi['image_rx'] = 1
        mi['image_ry'] = 1
        mi['StopInfo']['status'] = 0x10  # SPC_CMD_STOP
        mi['StopInfo']['cur_page'] = 1
        # line + frame clocks, end-of-frame, first-frame
        mi['StopInfo']['flags'] = (1 << 1) | (1 << 2) | (1 << 7) | (1 << 8)
        mi['StopInfo']['cur_step'] = 1
        mi['StopInfo']['cur_cycle'] = 1
        # mi['FCSInfo']['fcs_decay_calc'] = 1 << 5  # bit 5: PS FLIM 3D image
    try:
        mod_type_code = int(mod_type.rsplit('-', 1)[1])
    except (IndexError, ValueError):
        mod_type_code = 0
    mi['mod_type_code'] = mod_type_code
    if pix_time is not None:
        mi['pix_clk'] = 1 if meas_mode == 'scan' else 0
        mi['pix_time'] = pix_time
        mi['HISTInfoExt']['pixel_time'] = pix_time
    if image_size is not None:
        if meas_mode == 'image':
            # MeasureInfo is truncated to 512 bytes, excluding minfo_ext
            warnings.warn(
                'image_size is ignored for meas_mode="image"',
                UserWarning,
                stacklevel=2,
            )
        else:
            mi['extension_used'] = 1
            mi['minfo_ext']['image_size'] = image_size

    meas_info_bytes = mi.tobytes()
    if meas_mode == 'image':
        # SPCM writes 512-byte MeasureInfo for FIFO Image mode
        meas_info_bytes = meas_info_bytes[:512]

    # compute file layout (sections written sequentially)
    header_size = numpy.dtype(FILE_HEADER).itemsize  # 42
    block_header_size = numpy.dtype(BLOCK_HEADER).itemsize  # 22

    info_offs = header_size
    setup_offs = info_offs + len(info_bytes)
    meas_desc_offs = setup_offs + len(setup_bytes)
    block_hdr_offs = meas_desc_offs + len(meas_info_bytes)
    data_offs = block_hdr_offs + block_header_size
    data_bytes = data.tobytes()
    if compress:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr('data', data_bytes)
        write_bytes: bytes = buf.getvalue()
    else:
        write_bytes = data_bytes
    next_block_offs = data_offs + len(write_bytes)

    # BHFileBlockHeader revision 15 layout
    # data_offs_ext/next_block_offs_ext hold bits 32-39 for files >4 GB
    bh = numpy.zeros(1, dtype=numpy.dtype(BLOCK_HEADER))
    bh['data_offs'] = data_offs & 0xFFFFFFFF
    bh['data_offs_ext'] = (data_offs >> 32) & 0xFF
    bh['next_block_offs'] = next_block_offs & 0xFFFFFFFF
    bh['next_block_offs_ext'] = (next_block_offs >> 32) & 0xFF
    if meas_mode == 'scan':
        # MEAS_DATA_FROM_FILE | PAGE_BLOCK
        # TODO: use CALC_DATA?
        bh['block_type'] = 0x03 | 0x10 | block_dtype
        bh['lblock_no'] = 1
    else:
        # FIFO_DATA_FROM_FILE | IMG_BLOCK
        bh['block_type'] = 0x09 | 0x60 | block_dtype
        bh['lblock_no'] = (0x6 << 20) | 1  # IMG_BLOCK content bits + channel 1
    if compress:
        bh['block_type'] |= 0x1000

    bh['meas_desc_block_no'] = 0
    bh['block_length'] = len(data_bytes)
    block_header_bytes = bh.tobytes()

    # bhfile_header
    fh = numpy.zeros(1, dtype=numpy.dtype(FILE_HEADER))
    fh['revision'] = file_revision
    fh['info_offs'] = info_offs
    fh['info_length'] = len(info_bytes)
    fh['setup_offs'] = setup_offs
    fh['setup_length'] = len(setup_bytes)
    fh['data_block_offs'] = block_hdr_offs
    fh['no_of_data_blocks'] = 1
    fh['data_block_length'] = len(data_bytes)
    fh['meas_desc_block_offs'] = meas_desc_offs
    fh['no_of_meas_desc_blocks'] = 1
    fh['meas_desc_block_length'] = len(meas_info_bytes)
    fh['header_valid'] = 0x5555
    fh['reserved1'] = 1  # number of data blocks if no_of_data_blocks=0x7FFF
    # compute checksum
    # sum of all 21 shorts in the 42-byte header must equal 0x55AA
    file_header_bytes = fh.tobytes()
    words = numpy.frombuffer(file_header_bytes[:40], dtype='<u2')
    fh['chksum'] = (0x55AA - int(words.sum())) & 0xFFFF
    file_header_bytes = fh.tobytes()

    # open and write
    if mode is None:
        mode = 'wb'
    elif mode[-1:] != 'b':
        mode = mode + 'b'  # type: ignore[assignment]

    close = False
    fout: IO[bytes]
    if isinstance(file, str | os.PathLike):
        fout = open(file, mode)  # noqa: SIM115
        close = True
    else:
        fout = file
    try:
        fout.write(file_header_bytes)
        fout.write(info_bytes)
        fout.write(setup_bytes)
        fout.write(meas_info_bytes)
        fout.write(block_header_bytes)
        fout.write(write_bytes)
    finally:
        if close:
            fout.close()


def record_dtype(
    record: Record | Record1 | Record2, size: int, /
) -> numpy.dtype[Any]:
    """Return numpy dtype for record not exceeding size bytes."""
    if size <= 0:
        msg = f'{size=} <= 0'
        raise ValueError(msg)
    fields = len(record)
    dtype = numpy.dtype(record)
    while dtype.itemsize > size and fields > 0:
        # last_dtype = record[-1][1]
        # if (
        #     isinstance(last_dtype, list)
        #     and dtype.itemsize - size < numpy.dtype(last_dtype).itemsize
        # ):
        #     record = record.copy()
        #     record[-1] = (
        #         record[-1][0],
        #         record_dtype(last_dtype, dtype.itemsize - size).descr
        #     )
        #     dtype = numpy.dtype(record)
        #     break
        fields -= 1
        dtype = numpy.dtype(record[:fields])
    # if dtype.itemsize != size:
    #    logger().warning(f'record size {dtype.itemsize} != {size}')
    return dtype


def record_str(name: str, record: numpy.recarray[Any, Any] | None) -> str:
    """Return numpy recarray formatted as string."""
    if record is None:
        return f'{name}: None'
    lines = []
    for descr in record.dtype.descr:
        key, dtype = descr[:2]
        value = record[key]
        if isinstance(dtype, list):
            lines.append(record_str(key, value))
        elif dtype.startswith('|S'):
            if isinstance(value, numpy.ndarray):
                value = [stripnull(v.tobytes()) for v in value.flat]
                lines.append(f'{key}: {value}')
            else:
                lines.append(f'{key}: {bytes(stripnull(value))!r}')
        else:
            lines.append(f'{key}: {value}')
    return indent(f'{name}:', *lines)


def zipfile_decode(data: bytes | memoryview, out: NDArray[Any], /) -> int:
    """Decompress first file in ZIP archive into C-contiguous array.

    Return number of bytes written to `out`.

    """
    # TODO: replace this with simple ZIP parsing and direct zlib.decompress?
    buffer = out.reshape(-1).view(numpy.uint8)

    def read(zf: zipfile.ZipFile) -> int:
        info = zf.filelist[0]
        if info.file_size > len(buffer):
            # some files, e.g. Bruker PLIM, store larger ZIP members
            logger().warning(
                f'ZIP member size {info.file_size} > {len(buffer)}'
            )
        with zf.open(info) as fh:
            assert isinstance(fh, zipfile.ZipExtFile)
            return fh.readinto(buffer)

    try:
        # MemoryReader avoids extra copy of data
        with zipfile.ZipFile(MemoryReader(data)) as zf:
            return read(zf)
    except zipfile.BadZipFile:
        # the EOCD record may be missing one trailing byte
        # https://github.com/cgohlke/sdtfile/issues/8
        bio = io.BytesIO(bytes(data) + b'\x00')
        with zipfile.ZipFile(bio) as zf:
            return read(zf)


def lz4frame_decode(data: bytes | memoryview, out: NDArray[Any], /) -> int:
    """Decode LZ4 frame into C-contiguous array.

    Return number of bytes written to `out`.

    """
    imagecodecs: ModuleType | None = None
    with contextlib.suppress(ImportError):
        import imagecodecs

    if imagecodecs is not None and imagecodecs.LZ4F.available:
        # TODO: imagecodecs > 2026.10.10 can decode directly into out
        buffer = out.reshape(-1).view(numpy.uint8)
        return len(imagecodecs.lz4f_decode(data, out=buffer))

    try:
        import lz4.frame
    except ImportError:
        msg = (
            'the imagecodecs or lz4 packages are required '
            'to read LZ4-compressed SDT files'
        )
        raise ImportError(msg) from None

    decompressor = lz4.frame.LZ4FrameDecompressor()
    buffer = out.reshape(-1).view(numpy.uint8)
    decoded = decompressor.decompress(data, max_length=len(buffer))
    buffer[: len(decoded)] = numpy.frombuffer(decoded, numpy.uint8)
    return len(decoded)


def indent(*args: Any) -> str:
    """Return joined string representations of objects with indented lines."""
    text = '\n'.join(str(arg) for arg in args)
    return '\n'.join('  ' + line for line in text.splitlines() if line)[2:]


def stripnull(
    string: bytes,
    /,
    null: bytes | None = None,
    *,
    first: bool = True,
) -> bytes:
    r"""Return string truncated at first or trailing null characters.

    Use to clean NULL terminated C strings.

    Parameters:
        string: Byte string to process.
        null: Null character to search for (default: b'\x00').
        first:
            If True, truncate at first null.
            If False, remove trailing nulls.

    >>> stripnull(b'bytes\x00\x00')
    b'bytes'
    >>> stripnull(b'bytes\x00bytes\x00\x00', first=False)
    b'bytes\x00bytes'

    """
    if null is None:
        null = b'\x00'
    if first:
        i = string.find(null)
        return string if i < 0 else string[:i]
    null_ = null[0]
    i = len(string)
    while i:
        i -= 1
        if string[i] != null_:
            break
    else:
        i = -1
    return string[: i + 1]


def logger() -> logging.Logger:
    """Return logger for sdtfile module."""
    return logging.getLogger('sdtfile')


def askopenfilename(**kwargs: Any) -> str:
    """Return file name from Tkinter's file open dialog."""
    from tkinter import Tk, filedialog

    root = Tk()
    root.withdraw()
    root.update()
    filenames = filedialog.askopenfilename(**kwargs)
    root.destroy()
    return filenames


def main(argv: list[str] | None = None) -> int:
    """Command line usage main function.

    Preview image and metadata in specified files or all files in directory.

    ``python -m sdtfile file_or_directory``

    """
    import time
    from glob import glob

    imshow: Any
    try:
        from matplotlib import pyplot
        from tifffile import imshow
    except ImportError:
        imshow = None

    if argv is None:
        argv = sys.argv

    if len(argv) == 1:
        path = askopenfilename(
            title='Select an SDT file',
            filetypes=[('SDT files', '*.sdt'), ('All files', '*')],
        )
        files = [path] if path else []
    else:
        files = []
        for arg in argv[1:]:
            if '*' in arg or '?' in arg:
                files.extend(glob(arg))
            elif os.path.isdir(arg):
                files.extend(glob(f'{arg}/**/*.sdt', recursive=True))
            else:
                files.append(arg)

    for fname in files:
        try:
            start = time.perf_counter()
            with SdtFile(fname) as sdt:
                duration = time.perf_counter() - start
                print(sdt, end='\n\n')  # noqa: T201
                for i, block in enumerate(sdt.blocks):
                    data = block.asarray()
                    print(f'{data.shape} {data.dtype}')  # noqa: T201
                    if imshow is not None:
                        imshow(
                            numpy.moveaxis(data, -1, 0),
                            title=f'{fname} [{i}]',
                            show=False,
                            photometric='minisblack',
                            interpolation='None',
                        )
            print(f'\nDuration: {duration * 1e3:.1f} ms')  # noqa: T201
            if imshow is not None:
                pyplot.show()
        except Exception:
            import traceback

            print('Failed to read', fname)  # noqa: T201
            traceback.print_exc()
            print()  # noqa: T201
            continue

    return 0


if __name__ == '__main__':
    sys.exit(main())
