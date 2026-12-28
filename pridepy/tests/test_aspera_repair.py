"""Repair of Aspera downloads that EBI's server wrote error responses into."""

import hashlib
import subprocess
from unittest.mock import patch

import pytest

from pridepy.download.pride import PrideProvider

MARGIN = 1024


@pytest.fixture(autouse=True)
def ascp_binary(monkeypatch):
    # Finding the bundled binary can itself call subprocess.run, which is faked here.
    monkeypatch.setenv("PRIDEPY_ASCP", "/bin/ascp")


ERROR = (
    b"<Error><Code>ConnectionClosedException</Code><Message>Premature end of "
    b"Content-Length delimited message body</Message><ErrorMessage/><RequestId/></Error>"
)
ORIGINAL = bytes(range(256)) * 400
CHECKSUM = hashlib.md5(ORIGINAL).hexdigest()
RECORD = {
    "fileName": "a.raw",
    "accession": "PXD000001",
    "publicFileLocations": [
        {"name": "FTP Protocol", "value": "ftp://ftp.pride.ebi.ac.uk/pride/a.raw"},
        {"name": "Aspera Protocol", "value": "prd_ascp@fasp.ebi.ac.uk:pride/a.raw"},
    ],
}


def damaged(*offsets, content=ORIGINAL):
    data = bytearray(content)
    for offset in offsets:
        data[offset : offset + len(ERROR)] = ERROR
    return bytes(data)


class FakeAscp:
    """Stands in for subprocess.run: each call serves the next of ``served`` (the
    last one repeats), whole or, with -@, only that range written in place."""

    def __init__(self, *served):
        self.served = list(served)
        self.ranges = []

    def __call__(self, argv, check):
        content = self.served.pop(0) if len(self.served) > 1 else self.served[0]
        if content is None:
            raise subprocess.CalledProcessError(1, argv)
        if "-@" not in argv:
            self.ranges.append(None)
            with open(argv[-1], "wb") as handle:
                handle.write(content)
            return
        start, end = map(int, argv[argv.index("-@") + 1].split(":"))
        self.ranges.append((start, end))
        with open(argv[-1], "r+b") as handle:
            handle.seek(start)
            handle.write(content[start:end])


def download(tmp_path, ascp, protocols=("aspera",), retries=1):
    with (
        patch.object(PrideProvider, "ASPERA_REPAIR_MARGIN_BYTES", MARGIN),
        patch("pridepy.download.pride.subprocess.run", side_effect=ascp),
    ):
        return PrideProvider._download_with_fallback(
            RECORD, str(tmp_path), list(protocols), CHECKSUM, "100M", max_protocol_retries=retries
        )


def test_only_damaged_ranges_are_fetched_again(tmp_path):
    near_start, near_end = 100, len(ORIGINAL) - len(ERROR)
    ascp = FakeAscp(damaged(near_start, 50_000, near_end), ORIGINAL)
    assert download(tmp_path, ascp)
    assert (tmp_path / "a.raw").read_bytes() == ORIGINAL
    assert ascp.ranges == [
        None,
        (0, near_start + len(ERROR) + MARGIN),
        (50_000 - MARGIN, 50_000 + len(ERROR) + MARGIN),
        (near_end - MARGIN, len(ORIGINAL)),
    ]


def test_nearby_errors_are_fetched_as_one_range(tmp_path):
    ascp = FakeAscp(damaged(50_000, 51_000), ORIGINAL)
    assert download(tmp_path, ascp)
    assert ascp.ranges == [None, (50_000 - MARGIN, 51_000 + len(ERROR) + MARGIN)]


@pytest.mark.parametrize("bad_refetch", [damaged(50_100), None], ids=["damaged", "ascp-fails"])
def test_bad_refetch_is_repaired_in_the_next_round(tmp_path, bad_refetch):
    ascp = FakeAscp(damaged(50_000), bad_refetch, ORIGINAL)
    assert download(tmp_path, ascp)
    assert (tmp_path / "a.raw").read_bytes() == ORIGINAL


def test_range_whose_refetch_stopped_midway_is_fetched_again(tmp_path):
    ascp = FakeAscp(damaged(50_000), ORIGINAL)

    def stops_midway_once(argv, check):
        ascp(argv, check)
        if len(ascp.ranges) == 2:  # the error's marker is overwritten, its end is not
            with open(argv[-1], "r+b") as handle:
                handle.seek(50_100)
                handle.write(ERROR[100:])
            raise subprocess.CalledProcessError(1, argv)

    assert download(tmp_path, stops_midway_once)
    assert ascp.ranges[1] == ascp.ranges[2]


def test_error_during_repair_falls_back_to_a_whole_file_retry(tmp_path):
    ascp = FakeAscp(damaged(50_000), ORIGINAL)
    with patch.object(PrideProvider, "_find_aspera_error_ranges", side_effect=OSError("boom")):
        assert download(tmp_path, ascp, retries=2)
    assert ascp.ranges == [None, None]


def test_damage_without_an_error_response_retries_the_whole_file(tmp_path):
    corrupted = b"X" * 10 + ORIGINAL[10:]
    ascp = FakeAscp(corrupted, ORIGINAL)
    assert download(tmp_path, ascp, retries=2)
    assert ascp.ranges == [None, None]


def test_unrepairable_file_fails_and_is_removed(tmp_path):
    ascp = FakeAscp(damaged(50_000))
    assert not download(tmp_path, ascp)
    assert len(ascp.ranges) == 1 + PrideProvider.ASPERA_REPAIR_ROUNDS
    assert not (tmp_path / "a.raw").exists()


def test_batch_download_repairs_before_falling_back(tmp_path):
    ascp = FakeAscp(damaged(50_000), ORIGINAL)
    with (
        patch("pridepy.download.pride.subprocess.run", side_effect=ascp),
        patch.object(PrideProvider, "save_checksum_file"),
        patch("pridepy.download.util.read_checksum_file", return_value={"a.raw": CHECKSUM}),
        patch.object(PrideProvider, "_download_with_fallback") as fallback,
    ):
        PrideProvider._download_files_batch(
            [RECORD], "PXD000001", str(tmp_path), False, protocol="aspera", checksum_check=True
        )
    fallback.assert_not_called()
    assert (tmp_path / "a.raw").read_bytes() == ORIGINAL
