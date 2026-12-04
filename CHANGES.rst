..
  This file is updated by setup.py. Do not edit.

Revisions
=========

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

- Fix BlockNo attribute names (breaking).
- Try power-of-two padded image shapes when block/adc_re > image_y * image_x.
- Support LZ4 compressed and larger than 4 GB data blocks (not tested).
- Update MeasureInfoExt structure with MeasStopInfoExt and MWL fields.
- Use BinaryFile for file I/O.
- Add simple CLI to preview data and metadata in SDT files.

2026.6.29

- Fix reading SDT files with truncated embedded ZIP files (#8).

2026.6.6

- Fix potential file handle leak in SdtFile init.
- Add options for memory-mapping and locked reading to BinaryFile.
- Add option to memory-map SDT files.
- Drop support for Python 3.11 and numpy 2.0 (SPEC0).
- Support Python 3.15.

2026.2.8

- Derive SdtFile from BinaryFile (breaking).
- Rename MEASURE_INFO.MeasHISTInfo to HISTInfo to match C struct (breaking).
- Revise shaping of FCS_BLOCK data (breaking).
- Fix code review issues.

2026.1.14

- Improve code quality.

2025.12.12

- Add new SPC modules and MEASURE_INFO_EXT fields.
- Drop support for Python 3.10.

2025.5.10

- Support Python 3.14.

2025.3.25

- Fix shape of data with routing channels.
- Drop support for Python 3.9, support Python 3.13.

2024.12.6

- Fix read MeasureInfo fields as scalars (breaking).
- Update some structure field names with BH reference (breaking).
- Parse some SetupBlock binary structures (#7).
- Include more information in str(SdtFile).
- Add subtype to FileRevision.

2024.11.24

- Update MEASURE_INFO_EXT struct to SPCM v.9.9 (breaking).

2024.5.24

- Fix docstring examples not correctly rendered on GitHub.

2024.4.24

- Support NumPy 2.

2023.9.28

- Update structs to SPCM v.9.66 (breaking).
- Shorten MEASURE_INFO struct to meas_desc_block_length.

2023.8.30

- Fix linting issues.
- Add py.typed marker.
- Drop support for Python 3.8 and numpy < 1.22 (NEP29).

2022.9.28

- Convert docstrings to Google style with Sphinx directives.

2022.2.2

- Add type hints.
- Drop support for Python 3.7 and numpy < 1.19 (NEP29).

2021.11.18

- Fix reading FLIM files created by Prairie View software (#5).

2021.3.21

- Add sdt2dat script.

2020.12.10

- Fix shape of non-square frames.

2020.8.3

- Fix integer overflow (#3).
- Support os.PathLike file names.

2020.1.1

- Fix reading MCS_BLOCK data.
- Remove support for Python 2.7 and 3.5.
- Update copyright.

2019.7.28

- Fix reading compressed, multi-channel data.

2018.9.22

- Use str, not bytes for ASCII data.

2018.8.29

- Move module into sdtfile package.

2018.2.7

- Bug fixes.

2016.3.30

- Support revision 15 files and compression.

2015.1.29

- Read SPC DLL data files.

2014.9.5

- Fix reading multiple MEASURE_INFO records.
- …
