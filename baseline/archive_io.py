"""Open the available HDF5 chunks in a verified prefix of an official dataset."""
import io
import os
import tarfile
from contextlib import contextmanager


@contextmanager
def open_h5_prefix(path, member_name):
    """Yield the HDF5 file and the number of data bytes physically available."""
    import h5py
    import hdf5plugin  # Registers the original datasets' Blosc compression filter.
    import zstandard

    with path.open("rb") as source, zstandard.ZstdDecompressor().stream_reader(source) as stream:
        member = tarfile.TarInfo.frombuf(stream.read(512), "utf8", "strict")
        if member.name != member_name or not member.isfile():
            raise ValueError(f"Expected {member_name}, found {member.name}")
        data = stream.read()[:member.size]

    class PrefixReader(io.BytesIO):
        # HDF5 checks the declared file size on open. Reads must still fit in the prefix.
        def seek(self, offset, whence=os.SEEK_SET):
            if whence == os.SEEK_END:
                return super().seek(member.size + offset)
            return super().seek(offset, whence)

        def readinto(self, destination):
            count = super().readinto(destination)
            if count != len(destination):
                raise EOFError(f"Requested HDF5 data beyond the available prefix of {member.name}")
            return count

    with PrefixReader(data) as buffer, h5py.File(buffer, "r") as h5:
        yield h5, len(data)
