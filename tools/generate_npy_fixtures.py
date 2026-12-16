#!/usr/bin/env python3
"""Generate checked-in NPY test fixtures using NumPy 2.3.3."""

import argparse
from pathlib import Path

import numpy as np
from numpy.lib.format import write_array


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "src/test/resources/com/horako/javanpy/npy-header"
VALUE_FIXTURE_DIR = ROOT / "src/test/resources/com/horako/javanpy/npy-values"
STRUCTURED_FIXTURE_DIR = ROOT / "src/test/resources/com/horako/javanpy/npy-structured"
EXPECTED_NUMPY_VERSION = "2.3.3"


def save_fixture(
    name: str,
    array: np.ndarray,
    version: tuple[int, int],
    directory: Path = FIXTURE_DIR,
    allow_pickle: bool = False,
) -> None:
    path = directory / name
    with path.open("wb") as stream:
        write_array(stream, array, version=version, allow_pickle=allow_pickle)


def save_unsupported_fixtures() -> None:
    arrays = {
        "object_pickle.npy": np.array(["object fixture", 42], dtype=object),
        "string_dtype_pickle.npy": np.array(["variable", "strings"], dtype=np.dtypes.StringDType()),
    }
    for name, array in arrays.items():
        save_fixture(name, array, (1, 0), VALUE_FIXTURE_DIR, allow_pickle=True)


def save_eager_fixtures() -> None:
    save_fixture("v1_empty.npy", np.empty((2, 0, 3), dtype=">i8"), (1, 0))
    a, b, c = np.indices((2, 3, 4))
    tensor = (100 * a + 10 * b + c).astype(">i4")[:, np.newaxis, :, :]
    save_fixture("v1_tensor_c.npy", tensor, (1, 0))
    save_fixture("v1_tensor_fortran.npy", np.asfortranarray(tensor), (1, 0))


def save_string_fixtures() -> None:
    arrays = {
        "bytes_s1.npy": np.array([b"A", b"\xff", b""], dtype="S1"),
        "bytes_s8.npy": np.array([b"", b"A\0B", b"\xe8", "\u017elu\u0165".encode("utf-8")], dtype="S8"),
        "unicode_u1.npy": np.array(["A", "\U0001f600", ""], dtype="<U1"),
        "bytes_s0.npy": np.ndarray((3,), dtype="S0"),
        "unicode_u0.npy": np.ndarray((3,), dtype="U0"),
    }
    for marker, order in (("<", "le"), (">", "be")):
        arrays[f"unicode_u8_{order}.npy"] = np.array(
            ["", "A\0B", "P\u0159\u00edli\u0161", "\U0001f600", "x\0\0"], dtype=f"{marker}U8"
        )
    for name, array in arrays.items():
        save_fixture(name, array, (1, 0), VALUE_FIXTURE_DIR)

    for version in (1, 2, 3):
        for kind in ("S", "U"):
            matrix = np.array([["a", "b", "c"], ["d", "e", "f"]], dtype=f"{kind}2")
            for order, array in (("c", matrix), ("fortran", np.asfortranarray(matrix))):
                save_fixture(f"v{version}_{kind.lower()}_matrix_{order}.npy",
                             array, (version, 0), VALUE_FIXTURE_DIR)


def save_structured_fixtures() -> None:
    STRUCTURED_FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    calibration = np.zeros(2001, dtype=[("xp", "<f8"), ("fp", "<f8")])
    calibration["xp"] = np.arange(2001) / 2000
    calibration["fp"] = calibration["xp"] ** 2
    mixed = np.zeros(2, dtype=[
        ("signed8", "|i1"), ("unsigned8", "|u1"),
        ("signed16", "<i2"), ("unsigned16", ">u2"),
        ("signed32", ">i4"), ("unsigned32", "<u4"),
        ("signed64", "<i8"), ("unsigned64", ">u8"),
        ("float32", "<f4"), ("float64", ">f8"),
    ])
    for version in (1, 2, 3):
        save_fixture(f"v{version}_calibration.npy", calibration,
                     (version, 0), STRUCTURED_FIXTURE_DIR)
        save_fixture(f"v{version}_mixed.npy", mixed,
                     (version, 0), STRUCTURED_FIXTURE_DIR)

    layouts = {
        "reordered": np.dtype([("fp", ">f8"), ("xp", "<f4")]),
        "padded": np.dtype({
            "names": ["tag", "value"], "formats": ["|u1", ">f8"],
            "offsets": [0, 8], "itemsize": 24,
        }),
        "offsets": np.dtype({
            "names": ["tag", "value"], "formats": ["|u1", ">f8"],
            "offsets": [2, 16], "itemsize": 32,
        }),
        "aligned": np.dtype([("tag", "|u1"), ("value", "<f8"), ("code", "<u2")], align=True),
        "escaped": np.dtype([("quote'\"\\", "<i4"), ("line\nbreak", ">f8")]),
    }
    for name, dtype in layouts.items():
        save_fixture(f"v1_{name}.npy", np.zeros(2, dtype=dtype),
                     (1, 0), STRUCTURED_FIXTURE_DIR)
    save_fixture("v1_empty.npy", calibration[:0], (1, 0), STRUCTURED_FIXTURE_DIR)
    save_fixture("v3_unicode.npy", np.zeros(1, dtype=[("teplota_\u017e", "<f8"), ("\U0001f600", ">u4")]),
                 (3, 0), STRUCTURED_FIXTURE_DIR)


def save_structured_streaming_fixtures() -> None:
    STRUCTURED_FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    types = [
        ("signed8", "|i1"), ("unsigned8", "|u1"),
        ("signed16", "<i2"), ("unsigned16", ">u2"),
        ("signed32", ">i4"), ("unsigned32", "<u4"),
        ("signed64", "<i8"), ("unsigned64", ">u8"),
        ("float32", "<f4"), ("float64", ">f8"),
    ]
    for order in ("mixed", "le", "be"):
        marker = "<" if order == "le" else ">"
        dtype = [(name, code if order == "mixed" or code[0] == "|" else marker + code[1:])
                 for name, code in types]
        array = np.zeros(8, dtype=dtype)
        for name, code in types[:8]:
            width = np.dtype(code).itemsize * 8
            if code[1] == "i":
                array[name] = [-(2 ** (width - 1)), 2 ** (width - 1) - 1, -1, 0, 1, -2, 42, -42]
            else:
                array[name] = [0, 2 ** (width - 1) - 1, 2 ** (width - 1), 2 ** width - 1,
                               1, 2 ** width - 2, 42, 2 ** (width - 1) + 1]
        array["float32"] = np.array([
            0, 0x80000000, 0x3fc00000, 0x7f800000,
            0xff800000, 0x7fc12345, 1, 0x7f7fffff,
        ], dtype="<u4").view("<f4")
        array["float64"] = np.array([
            0, 0x8000000000000000, 0x3ff8000000000000, 0x7ff0000000000000,
            0xfff0000000000000, 0x7ff8123456789abc, 1, 0x7fefffffffffffff,
        ], dtype="<u8").view("<f8")
        save_fixture(f"v1_stream_{order}.npy", array, (1, 0), STRUCTURED_FIXTURE_DIR)

    layouts = {
        "offsets": np.dtype({
            "names": ["tag", "value", "code"], "formats": ["|u1", ">f8", "<u2"],
            "offsets": [3, 16, 27], "itemsize": 40,
        }),
        "aligned": np.dtype([("tag", "|u1"), ("value", "<f8"), ("code", "<u2")], align=True),
    }
    for name, dtype in layouts.items():
        array = np.zeros(2, dtype=dtype)
        array.view("u1")[:] = 0xa5
        array["tag"] = [7, 255]
        array["value"] = [-1.25, 3.5]
        array["code"] = [65535, 0x1234]
        save_fixture(f"v1_stream_{name}.npy", array, (1, 0), STRUCTURED_FIXTURE_DIR)


def save_structured_string_fixtures() -> None:
    STRUCTURED_FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    mixed = np.zeros(2, dtype=[
        ("city", "<U20"), ("population", "<i4"), ("country", "|S2"),
        ("unicode_be", ">U3"), ("bytes_zero", "S0"), ("unicode_zero", "<U0"),
    ])
    mixed["city"] = ["Praha", "P\u0159\u00edbram"]
    mixed["population"] = [1400000, 33000]
    mixed["country"] = [b"CZ", b"CZ"]
    mixed["unicode_be"] = ["A\0B", "\U0001f600"]
    zero = np.zeros(3, dtype=[("bytes", "S0"), ("unicode", "<U0")])
    assert mixed.dtype.fields["bytes_zero"][0].itemsize == 0
    assert mixed.dtype.fields["unicode_zero"][0].itemsize == 0
    assert zero.dtype.itemsize == 0
    for version in (1, 2, 3):
        for name, array in (("string_mixed", mixed), ("string_empty", mixed[:0]), ("string_zero", zero)):
            save_fixture(f"v{version}_{name}.npy", array, (version, 0), STRUCTURED_FIXTURE_DIR)

    padded = np.zeros(2, dtype={
        "names": ["bytes_zero", "city", "country", "unicode_zero", "population"],
        "formats": ["S0", ">U2", "S2", "<U0", "<i4"],
        "offsets": [3, 3, 14, 16, 20], "itemsize": 28,
    })
    padded.view("u1")[:] = 0xa5
    padded["city"] = ["A", "\U0001f600"]
    padded["country"] = [b"CZ", b"GB"]
    padded["population"] = [7, 42]
    save_fixture("v1_string_padded.npy", padded, (1, 0), STRUCTURED_FIXTURE_DIR)

    values = np.zeros(3, dtype=[
        ("bytes", "S8"), ("text_le", "<U6"), ("text_be", ">U6"),
        ("zero_s", "S0"), ("zero_u", "<U0"), ("number", ">i2"),
    ])
    values["bytes"] = [b"A\0B\0", "P\u0159\u00ed".encode("utf-8"), b"\xff\x80"]
    values["text_le"] = ["A\0B", "P\u0159\u00ed", "\U0001f600"]
    values["text_be"] = ["\U0001f600\0Z", "\u017dlu\u0165", "\ufeff\ufdd0\U0010ffff"]
    values["number"] = [-1, 0x1234, -32768]
    for version in (1, 3):
        save_fixture(f"v{version}_string_values.npy", values, (version, 0), STRUCTURED_FIXTURE_DIR)

    columns = np.zeros(3, dtype={
        "names": ["short", "city", "long", "unicode_be", "tag", "population"],
        "formats": ["S2", "<U8", "S7", ">U3", "S1", ">i4"],
        "offsets": [2, 4, 39, 48, 60, 64], "itemsize": 72,
    })
    columns.view("u1")[:] = 0xa5
    columns["short"] = [b"A", b"BC", b"DE"]
    columns["city"] = ["P\u0159\u00edbram", "\U0001f600\0Z", "Brno"]
    columns["long"] = [b"K\0X", "P\u0159\u00ed".encode("utf-8"), b"\xffQ\0R"]
    columns["unicode_be"] = ["\U0001f600", "A\0B", "\u017d"]
    columns["tag"] = [b"!", b"?", b"#"]
    columns["population"] = [7, -42, 33000]
    for version in (1, 2, 3):
        save_fixture(f"v{version}_string_columns.npy", columns, (version, 0), STRUCTURED_FIXTURE_DIR)


def save_structured_subarray_fixtures() -> None:
    STRUCTURED_FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    shows = np.zeros(2, dtype=[
        ("show_id", "<i4"), ("content_id", "<U18"), ("embedding", "<f4", (128,)),
    ])
    shows["show_id"] = [7, 42]
    shows["content_id"] = ["show-7", "show-42"]
    shows["embedding"] = np.arange(256, dtype="<f4").reshape(2, 128)
    profiles = np.zeros(2, dtype=[("profile_id", "<i8"), ("embedding", "<f4", (128,))])
    profiles["profile_id"] = [123, 456]
    profiles["embedding"] = -shows["embedding"]
    channels = np.zeros(2, dtype=[
        ("profile_id", "<i8"), ("channel_numbers", "<i4", (5,)), ("channel_scores", "<f4", (5,)),
    ])
    channels["profile_id"] = profiles["profile_id"]
    channels["channel_numbers"] = np.arange(10, dtype="<i4").reshape(2, 5)
    channels["channel_scores"] = channels["channel_numbers"] / 2

    padded = np.zeros(2, dtype={
        "names": ["matrix", "labels", "text_\u017e", "tag"],
        "formats": [(">i2", (2, 3)), ("|S3", (2,)), (">U2", (2, 2)), "|u1"],
        "offsets": [2, 16, 24, 56], "itemsize": 64,
    })
    padded.view("u1")[:] = 0xa5
    padded["matrix"] = np.arange(12, dtype=">i2").reshape(2, 2, 3)
    padded["labels"] = [[b"A", b"BC"], [b"DE", b"F"]]
    padded["text_\u017e"] = [[["A", "\u017d"], ["\U0001f600", "BC"]], [["X", "Y"], ["Z", ""]]]
    padded["tag"] = [1, 2]

    shapes = np.zeros(2, dtype=[
        ("empty_vector", ">i4", (0,)), ("empty_matrix", "<f4", (3, 0)),
        ("zero_s", "|S0"), ("zero_u", "<U0"), ("scalar", "<i4", ()), ("singleton", "<i4", (1,)),
    ])
    zero_record = np.zeros(2, dtype=[("empty_s", "|S2", (0,)), ("empty_u", ">U3", (3, 0))])
    numeric = np.zeros(1, dtype=[
        ("i1", "|i1", (2,)), ("u1", "|u1", (2,)),
        ("i2", "<i2", (2,)), ("u2", ">u2", (2,)),
        ("i4", ">i4", (2,)), ("u4", "<u4", (2,)),
        ("i8", "<i8", (2,)), ("u8", ">u8", (2,)),
        ("f4le", "<f4", (2,)), ("f4be", ">f4", (2,)),
        ("f8le", "<f8", (2,)), ("f8be", ">f8", (2,)),
    ])
    for width in (1, 2, 4, 8):
        half_range = 1 << (width * 8 - 1)
        numeric[f"i{width}"][0] = [-half_range, half_range - 1]
        numeric[f"u{width}"][0] = [half_range, 2 * half_range - 1]
    for field in ("f4le", "f4be", "f8le", "f8be"):
        numeric[field][0] = [-0.0, 1.25]
    for name, array, version in (
        ("shows", shows, 1), ("profiles", profiles, 2), ("profiles_empty", profiles[:0], 2),
        ("channels", channels, 3), ("padded", padded, 3), ("shapes", shapes, 1),
        ("zero_record", zero_record, 2), ("numeric", numeric, 3),
    ):
        save_fixture(f"v{version}_subarray_{name}.npy", array, (version, 0), STRUCTURED_FIXTURE_DIR)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--unsupported-only",
        action="store_true",
        help="generate only the object and StringDType rejection fixtures",
    )
    parser.add_argument("--strings-only", action="store_true", help="generate only S and U fixtures")
    parser.add_argument("--eager-only", action="store_true", help="generate only empty and higher-rank eager fixtures")
    parser.add_argument("--structured-only", action="store_true", help="generate only structured metadata fixtures")
    parser.add_argument("--structured-streaming-only", action="store_true",
                        help="generate only structured streaming fixtures")
    parser.add_argument("--structured-strings-only", action="store_true",
                        help="generate only structured string fixtures")
    args = parser.parse_args()
    if np.__version__ != EXPECTED_NUMPY_VERSION:
        raise SystemExit(
            f"Expected NumPy {EXPECTED_NUMPY_VERSION}, found {np.__version__}; "
            "install the documented version to regenerate fixtures."
        )

    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    VALUE_FIXTURE_DIR.mkdir(parents=True, exist_ok=True)

    if args.unsupported_only:
        save_unsupported_fixtures()
        print(f"Generated unsupported NPY fixtures with NumPy {np.__version__}")
        return

    if args.strings_only:
        save_string_fixtures()
        print(f"Generated string NPY fixtures with NumPy {np.__version__}")
        return

    if args.eager_only:
        save_eager_fixtures()
        print(f"Generated eager NPY fixtures with NumPy {np.__version__}")
        return

    if args.structured_streaming_only:
        save_structured_streaming_fixtures()
        print(f"Generated structured streaming NPY fixtures with NumPy {np.__version__}")
        return

    if args.structured_strings_only:
        save_structured_string_fixtures()
        print(f"Generated structured string fixtures with NumPy {np.__version__}")
        return

    if args.structured_only:
        save_structured_fixtures()
        save_structured_streaming_fixtures()
        save_structured_string_fixtures()
        save_structured_subarray_fixtures()
        print(f"Generated structured NPY fixtures with NumPy {np.__version__}")
        return

    scalar = np.array(7, dtype=np.dtype("<i4"))
    vector = np.array([1, 2, 3, 4], dtype=np.dtype("<i4"))
    matrix = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.dtype("<i4"))

    save_fixture("v1_scalar.npy", scalar, (1, 0))
    save_fixture("v1_vector.npy", vector, (1, 0))
    save_fixture("v1_matrix_c.npy", matrix, (1, 0))
    save_fixture("v1_matrix_fortran.npy", np.asfortranarray(matrix), (1, 0))
    save_fixture("v2_matrix_c.npy", matrix, (2, 0))
    save_fixture("v2_matrix_fortran.npy", np.asfortranarray(matrix), (2, 0))
    save_fixture("v3_matrix_c.npy", matrix, (3, 0))
    save_fixture("v3_matrix_fortran.npy", np.asfortranarray(matrix), (3, 0))
    save_eager_fixtures()

    values = {
        "bool.npy": np.array([False, True, False, True], dtype=np.bool_),
        "bool_noncanonical.npy": np.frombuffer(bytes([0, 1, 2, 255]), dtype=np.bool_),
        "uint64_be.npy": np.array([0, 1, 2**63 - 1, 2**63, 2**64 - 1], dtype=">u8"),
        "float32_le.npy": np.array([0.0, -0.0, 1.5, np.inf, -np.inf, np.nan], dtype="<f4"),
        "float64_be.npy": np.array([0.0, -0.0, 1.5, np.inf, -np.inf, np.nan], dtype=">f8"),
    }
    for marker, order in (("<", "le"), (">", "be")):
        values[f"int16_{order}.npy"] = np.array([0x1234, -0x1234], dtype=f"{marker}i2")
        values[f"int32_{order}.npy"] = np.array([0x12345678, -0x1234567], dtype=f"{marker}i4")
        values[f"uint64_mixed_{order}.npy"] = np.array(
            [0x0123456789ABCDEF, 0xFEDCBA9876543210], dtype=f"{marker}u8"
        )
    for name, array in values.items():
        save_fixture(name, array, (1, 0), VALUE_FIXTURE_DIR)
    save_unsupported_fixtures()
    save_string_fixtures()
    save_structured_fixtures()
    save_structured_streaming_fixtures()
    save_structured_string_fixtures()
    save_structured_subarray_fixtures()

    print(f"Generated NPY fixtures with NumPy {np.__version__}")


if __name__ == "__main__":
    main()
