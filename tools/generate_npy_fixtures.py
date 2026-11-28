#!/usr/bin/env python3
"""Generate checked-in NPY test fixtures using NumPy 2.3.3."""

import argparse
from pathlib import Path

import numpy as np
from numpy.lib.format import write_array


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "src/test/resources/com/horako/javanpy/npy-header"
VALUE_FIXTURE_DIR = ROOT / "src/test/resources/com/horako/javanpy/npy-values"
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--unsupported-only",
        action="store_true",
        help="generate only the object and StringDType rejection fixtures",
    )
    parser.add_argument("--strings-only", action="store_true", help="generate only S and U fixtures")
    parser.add_argument("--eager-only", action="store_true", help="generate only empty and higher-rank eager fixtures")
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

    print(f"Generated NPY fixtures with NumPy {np.__version__}")


if __name__ == "__main__":
    main()
