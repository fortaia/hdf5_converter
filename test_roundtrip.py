#!/usr/bin/env python3
"""Round-trip test: write FFTW r2c binary, convert with fftw2hdf, verify HDF5 output.

Tests the binary format conversion directly (no actual FFT needed).
Grid (Ni, Nj, Nk) = (16, 8, 4), double precision.
Run after building fftw2hdf:  python3 test_roundtrip.py
"""
import numpy as np
import subprocess
import os
import sys
import tempfile


def write_fftw_binary(ref_coeffs, path, dtype):
    """
    Write complex array ref_coeffs[Ni//2, Nj, Nk] as FFTW r2c binary.

    On-disk layout: (Ni, Nj, Nk) reals in Fortran column-major order,
    where for each (j,k) pair the i-axis stores interleaved Re/Im for
    the first Ni//2 complex values. The last complex plane is omitted.
    """
    Nhalf, Nj, Nk = ref_coeffs.shape
    Ni = 2 * Nhalf
    # Build real array (Ni, Nj, Nk), Fortran column-major
    real_arr = np.zeros((Ni, Nj, Nk), dtype=dtype)
    real_arr[0::2, :, :] = ref_coeffs.real   # Re at even i (0-based)
    real_arr[1::2, :, :] = ref_coeffs.imag   # Im at odd  i (0-based)
    # Write column-major (Fortran order) binary stream
    real_arr.flatten(order='F').tofile(path)


def run_test(nranks, dtype, Ni, Nj, Nk):
    rng = np.random.default_rng(42)
    Nhalf = Ni // 2

    # Reference: known complex coefficients (Nhalf, Nj, Nk)
    ref = (rng.standard_normal((Nhalf, Nj, Nk))
           + 1j * rng.standard_normal((Nhalf, Nj, Nk))).astype(
               np.complex128 if dtype == np.float64 else np.complex64)

    with tempfile.TemporaryDirectory() as tmpdir:
        bin_path = os.path.join(tmpdir, 'field.bin')
        h5_path  = os.path.join(tmpdir, 'field.h5')

        write_fftw_binary(ref, bin_path, dtype)

        cmd = ['mpirun', '-np', str(nranks), './fftw2hdf',
               '--input', bin_path, '--nx', str(Ni), '--ny', str(Nj),
               '--nz', str(Nk), '--output', h5_path]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f'FAIL [{dtype.__name__}, nranks={nranks}]: converter exited {result.returncode}')
            print(result.stdout)
            print(result.stderr)
            return False

        try:
            import h5py
        except ImportError:
            print('SKIP: h5py not installed')
            return True

        with h5py.File(h5_path, 'r') as f:
            out = f['/data'][()]
        # h5py >= 2.9 reads compound {r,i} as complex automatically;
        # older h5py returns structured array
        if hasattr(out.dtype, 'names') and out.dtype.names:
            out = out['r'] + 1j * out['i']

        # HDF5 Fortran API reverses dimension order for C readers.
        # Fortran ds_dims=[Ni/2+1, Nj, Nk] → h5py shape (Nk, Nj, Ni/2+1).
        # Fortran readers see (Ni/2+1, Nj, Nk) correctly; the reversal in h5py
        # is expected for any HDF5 file written by the Fortran API.
        expected_shape = (Nk, Nj, Ni // 2 + 1)
        if out.shape != expected_shape:
            print(f'FAIL: shape {out.shape} != {expected_shape}')
            return False

        tol = 1e-5 if dtype == np.float32 else 1e-12
        ref_t = ref.transpose(2, 1, 0)   # (Nhalf,Nj,Nk) → (Nk,Nj,Nhalf)
        if not np.allclose(out[:, :, :Nhalf], ref_t, atol=tol, rtol=0):
            err = np.abs(out[:, :, :Nhalf] - ref_t).max()
            print(f'FAIL: coefficient mismatch, max_err={err:.2e}')
            return False

        if not np.all(out[:, :, Nhalf] == 0):
            nz = np.abs(out[:, :, Nhalf]).max()
            print(f'FAIL: zero plane not zero, max_abs={nz:.2e}')
            return False

        print(f'PASS  dtype={out.dtype}  shape={out.shape}  nranks={nranks}')
        return True


def main():
    if not os.path.exists('./fftw2hdf'):
        print('ERROR: ./fftw2hdf not found — build first with: make')
        sys.exit(1)

    ok = True
    ok &= run_test(nranks=1,  dtype=np.float64, Ni=16, Nj=8, Nk=4)
    ok &= run_test(nranks=2,  dtype=np.float64, Ni=16, Nj=8, Nk=4)
    ok &= run_test(nranks=1,  dtype=np.float32, Ni=16, Nj=8, Nk=4)
    ok &= run_test(nranks=1,  dtype=np.float64, Ni=16, Nj=8, Nk=3)  # Nk not divisible by 2
    ok &= run_test(nranks=1,  dtype=np.float64, Ni=2,  Nj=4, Nk=2)  # minimum valid Ni
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
