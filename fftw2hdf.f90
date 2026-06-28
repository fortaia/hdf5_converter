! fftw2hdf.f90 — FFTW r2c binary → parallel HDF5 complex converter
!
! Converts a raw binary file containing FFTW real-to-complex (r2c) output
! to a parallel HDF5 file with a complex compound dataset {r, i}.
!
! Binary layout (Fortran column-major, little-endian x86 only):
!   Real field (Ni, Nj, Nk) → r2c → (Ni/2+1, Nj, Nk) complex
!   On disk: (Ni, Nj, Nk) reals, interleaved Re/Im in i-axis.
!   Last complex i-plane (always 0+0i) is NOT on disk; we add it back.
!   File size = Ni*Nj*Nk*sizeof(real); precision auto-detected from size.
!
! Output HDF5 dataset shape: (Ni/2+1, Nj, Nk) in Fortran indexing.
!   Fortran readers declare complex A(Ni/2+1, Nj, Nk) and read normally.
!   h5py (C order) will see the reversed shape (Nk, Nj, Ni/2+1); that is
!   expected for any HDF5 file written by the Fortran API.
!
! Compile:
!   mpif90 -O2 -I$(HDF5_DIR)/include -o fftw2hdf fftw2hdf.f90 \
!          -L$(HDF5_DIR)/lib -lhdf5_fortran -lhdf5
!   Requires HDF5 >= 1.10.0 (for h5pset_coll_metadata_write_f).
!
! Usage:
!   mpirun -np N ./fftw2hdf --input field.bin --nx NI --ny NJ --nz NK \
!                           --output field.h5 [--dataset /data]

program fftw2hdf
  use mpi
  use iso_fortran_env, only: int64
  implicit none

  integer :: ierr, my_rank, nranks, fh
  character(len=512) :: input_file, output_file, dataset_name, arg, val
  integer :: Ni, Nj, Nk, i_arg, num_args
  logical :: have_input, have_output, have_nx, have_ny, have_nz, file_exists
  integer(int64) :: file_size, expected_sp, expected_dp
  integer(kind=MPI_OFFSET_KIND) :: mpi_size

  call MPI_Init(ierr)
  call MPI_Comm_rank(MPI_COMM_WORLD, my_rank, ierr)
  call MPI_Comm_size(MPI_COMM_WORLD, nranks, ierr)

  ! Parse CLI: --input --output --nx --ny --nz [--dataset]
  dataset_name = '/data'
  have_input = .false.; have_output = .false.
  have_nx = .false.; have_ny = .false.; have_nz = .false.
  num_args = command_argument_count()
  i_arg = 1
  do while (i_arg <= num_args)
    call get_command_argument(i_arg, arg)
    if (i_arg < num_args) then
      call get_command_argument(i_arg + 1, val)
    else
      val = ''
    end if
    select case (trim(arg))
    case ('--input');   input_file   = trim(val); have_input  = .true.; i_arg = i_arg + 2
    case ('--output');  output_file  = trim(val); have_output = .true.; i_arg = i_arg + 2
    case ('--nx');      read(val,*) Ni;           have_nx     = .true.; i_arg = i_arg + 2
    case ('--ny');      read(val,*) Nj;           have_ny     = .true.; i_arg = i_arg + 2
    case ('--nz');      read(val,*) Nk;           have_nz     = .true.; i_arg = i_arg + 2
    case ('--dataset'); dataset_name = trim(val);                       i_arg = i_arg + 2
    case default;                                                       i_arg = i_arg + 1
    end select
  end do

  if (.not.(have_input .and. have_output .and. have_nx .and. have_ny .and. have_nz)) then
    if (my_rank == 0) write(*,'(a)') &
      'Usage: mpirun -np N ./fftw2hdf --input FILE --nx NI --ny NJ --nz NK' // &
      ' --output OUT [--dataset /data]'
    call MPI_Abort(MPI_COMM_WORLD, 1, ierr); stop
  end if

  if (nranks > Nk) then
    if (my_rank == 0) write(*,*) 'ERROR: nranks must not exceed Nk'
    call MPI_Abort(MPI_COMM_WORLD, 1, ierr); stop
  end if
  if (mod(Ni, 2) /= 0) then
    if (my_rank == 0) write(*,*) 'ERROR: Ni must be even for r2c binary layout'
    call MPI_Abort(MPI_COMM_WORLD, 1, ierr); stop
  end if

  file_exists = .false.
  if (my_rank == 0) INQUIRE(file=trim(output_file), exist=file_exists)
  call MPI_Bcast(file_exists, 1, MPI_LOGICAL, 0, MPI_COMM_WORLD, ierr)
  if (file_exists) then
    if (my_rank == 0) write(*,*) 'ERROR: output file already exists: ', trim(output_file)
    call MPI_Abort(MPI_COMM_WORLD, 1, ierr); stop
  end if

  call MPI_File_open(MPI_COMM_WORLD, trim(input_file), MPI_MODE_RDONLY, &
                     MPI_INFO_NULL, fh, ierr)
  if (ierr /= MPI_SUCCESS) then
    if (my_rank == 0) write(*,*) 'ERROR: cannot open input file: ', trim(input_file)
    call MPI_Abort(MPI_COMM_WORLD, 1, ierr); stop
  end if
  call MPI_File_get_size(fh, mpi_size, ierr)
  file_size = int(mpi_size, int64)

  expected_sp = int(Ni,int64) * int(Nj,int64) * int(Nk,int64) * 4_int64
  expected_dp = int(Ni,int64) * int(Nj,int64) * int(Nk,int64) * 8_int64

  if (file_size == expected_sp) then
    call convert_sp(fh, output_file, Ni, Nj, Nk, dataset_name, my_rank, nranks)
  else if (file_size == expected_dp) then
    call convert_dp(fh, output_file, Ni, Nj, Nk, dataset_name, my_rank, nranks)
  else
    if (my_rank == 0) then
      write(*,*) 'ERROR: file size mismatch — check Ni, Nj, Nk'
      write(*,*) '  File:    ', file_size, ' B'
      write(*,*) '  SP fit:  ', expected_sp, ' B'
      write(*,*) '  DP fit:  ', expected_dp, ' B'
    end if
    call MPI_File_close(fh, ierr)
    call MPI_Abort(MPI_COMM_WORLD, 1, ierr); stop
  end if

  call MPI_Finalize(ierr)
end program fftw2hdf


! ---------------------------------------------------------------------------
! Double-precision conversion
! ---------------------------------------------------------------------------
subroutine convert_dp(fh, output_file, Ni, Nj, Nk, dataset_name, my_rank, nranks)
  use mpi
  use hdf5
  use iso_fortran_env, only: real64, int64
  implicit none
  integer, parameter :: rp = real64

  integer, intent(inout) :: fh
  character(len=*), intent(in) :: output_file, dataset_name
  integer, intent(in)  :: Ni, Nj, Nk, my_rank, nranks

  integer :: base, extra, local_nk, k_start, ierr, real_bytes
  integer :: mpi_status(MPI_STATUS_SIZE), mem_type
  integer(kind=MPI_OFFSET_KIND) :: offset

  ! buf(2, Ni/2+1, Nj, local_nk): the complex field stored as real pairs.
  ! Leading dim 2 = [Re, Im] per element — identical memory layout to
  ! complex(rp)(Ni/2+1, Nj, local_nk). Used because h5dwrite_f has no
  ! complex overload; the HDF5 compound type {r,i} maps directly.
  ! Initialized to zero so the last i-plane (not on disk) stays 0+0i.
  real(rp), allocatable :: buf(:,:,:,:)

  integer(hid_t) :: file_id, fspace_id, mspace_id, dset_id
  integer(hid_t) :: fapl_id, dxpl_id, complex_tid
  integer(hsize_t) :: ds_dims(3), mem_dims(3), h5_offset(3)
  integer(size_t) :: rs_size
  integer :: hdferr

  base  = Nk / nranks
  extra = mod(Nk, nranks)
  if (my_rank < extra) then
    local_nk = base + 1
    k_start  = my_rank * (base + 1) + 1
  else
    local_nk = base
    k_start  = extra * (base + 1) + (my_rank - extra) * base + 1
  end if

  if (int(Ni,int64)*int(Nj,int64)*int(local_nk,int64) > 2147483647_int64) then
    if (my_rank == 0) write(*,*) 'ERROR: per-rank element count exceeds MPI INT_MAX. Increase nranks.'
    call MPI_Abort(MPI_COMM_WORLD, 1, ierr); stop
  end if

  allocate(buf(2, Ni/2+1, Nj, local_nk))
  buf = 0.0_rp

  ! MPI vector: Nj*local_nk blocks of Ni doubles (= Ni/2 Re+Im pairs),
  ! stride Ni+2 doubles (= one full row in buf: 2*(Ni/2+1) = Ni+2).
  real_bytes = storage_size(1.0_rp) / 8
  call MPI_Type_vector(Nj*local_nk, Ni, Ni+2, MPI_DOUBLE_PRECISION, mem_type, ierr)
  call MPI_Type_commit(mem_type, ierr)

  offset = int(k_start-1, MPI_OFFSET_KIND) * int(Nj, MPI_OFFSET_KIND) &
         * int(Ni, MPI_OFFSET_KIND) * int(real_bytes, MPI_OFFSET_KIND)
  call MPI_File_set_view(fh, offset, MPI_DOUBLE_PRECISION, MPI_DOUBLE_PRECISION, &
                         'native', MPI_INFO_NULL, ierr)
  call MPI_File_read_all(fh, buf, 1, mem_type, mpi_status, ierr)
  call MPI_Type_free(mem_type, ierr)
  call MPI_File_close(fh, ierr)

  call h5open_f(hdferr)

  call h5pcreate_f(H5P_FILE_ACCESS_F, fapl_id, hdferr)
  call h5pset_fapl_mpio_f(fapl_id, MPI_COMM_WORLD, MPI_INFO_NULL, hdferr)
  call h5pset_coll_metadata_write_f(fapl_id, .true., hdferr)

  call h5fcreate_f(trim(output_file), H5F_ACC_TRUNC_F, file_id, hdferr, &
                   access_prp=fapl_id)
  if (hdferr < 0) then
    if (my_rank == 0) write(*,*) 'ERROR: h5fcreate_f failed for: ', trim(output_file)
    call MPI_Abort(MPI_COMM_WORLD, 1, ierr); stop
  end if
  call h5pclose_f(fapl_id, hdferr)

  call h5pcreate_f(H5P_DATASET_XFER_F, dxpl_id, hdferr)
  call h5pset_dxpl_mpio_f(dxpl_id, H5FD_MPIO_COLLECTIVE_F, hdferr)

  ! Compound type {r,i} is byte-identical to Fortran complex(real64).
  rs_size = int(real_bytes, size_t)
  call h5tcreate_f(H5T_COMPOUND_F, 2*rs_size, complex_tid, hdferr)
  call h5tinsert_f(complex_tid, 'r', 0_size_t,  H5T_NATIVE_DOUBLE, hdferr)
  call h5tinsert_f(complex_tid, 'i', rs_size,   H5T_NATIVE_DOUBLE, hdferr)

  ! Dataset shape (Ni/2+1, Nj, Nk) in Fortran.
  ! Fortran readers: complex A(Ni/2+1, Nj, Nk); call h5dread_f(...)
  ds_dims = [int(Ni/2+1, hsize_t), int(Nj, hsize_t), int(Nk, hsize_t)]
  call h5screate_simple_f(3, ds_dims, fspace_id, hdferr)
  call h5dcreate_f(file_id, trim(dataset_name), complex_tid, fspace_id, dset_id, hdferr)
  if (hdferr < 0) then
    if (my_rank == 0) write(*,*) 'ERROR: h5dcreate_f failed'
    call MPI_Abort(MPI_COMM_WORLD, 1, ierr); stop
  end if

  mem_dims  = [int(Ni/2+1, hsize_t), int(Nj, hsize_t), int(local_nk, hsize_t)]
  h5_offset = [0_hsize_t, 0_hsize_t, int(k_start-1, hsize_t)]
  call h5screate_simple_f(3, mem_dims, mspace_id, hdferr)
  call h5sselect_hyperslab_f(fspace_id, H5S_SELECT_SET_F, h5_offset, mem_dims, hdferr)
  call h5dwrite_f(dset_id, complex_tid, buf, mem_dims, hdferr, &
                  mspace_id, fspace_id, dxpl_id)
  if (hdferr < 0) then
    if (my_rank == 0) write(*,*) 'ERROR: h5dwrite_f failed'
    call MPI_Abort(MPI_COMM_WORLD, 1, ierr); stop
  end if

  call h5sclose_f(mspace_id,  hdferr)
  call h5sclose_f(fspace_id,  hdferr)
  call h5dclose_f(dset_id,    hdferr)
  call h5tclose_f(complex_tid,hdferr)
  call h5pclose_f(dxpl_id,    hdferr)
  call h5fclose_f(file_id,    hdferr)
  call h5close_f(hdferr)

  deallocate(buf)
end subroutine convert_dp


! ---------------------------------------------------------------------------
! Single-precision conversion
! ---------------------------------------------------------------------------
subroutine convert_sp(fh, output_file, Ni, Nj, Nk, dataset_name, my_rank, nranks)
  use mpi
  use hdf5
  use iso_fortran_env, only: real32, int64
  implicit none
  integer, parameter :: rp = real32

  integer, intent(inout) :: fh
  character(len=*), intent(in) :: output_file, dataset_name
  integer, intent(in)  :: Ni, Nj, Nk, my_rank, nranks

  integer :: base, extra, local_nk, k_start, ierr, real_bytes
  integer :: mpi_status(MPI_STATUS_SIZE), mem_type
  integer(kind=MPI_OFFSET_KIND) :: offset

  real(rp), allocatable :: buf(:,:,:,:)

  integer(hid_t) :: file_id, fspace_id, mspace_id, dset_id
  integer(hid_t) :: fapl_id, dxpl_id, complex_tid
  integer(hsize_t) :: ds_dims(3), mem_dims(3), h5_offset(3)
  integer(size_t) :: rs_size
  integer :: hdferr

  base  = Nk / nranks
  extra = mod(Nk, nranks)
  if (my_rank < extra) then
    local_nk = base + 1
    k_start  = my_rank * (base + 1) + 1
  else
    local_nk = base
    k_start  = extra * (base + 1) + (my_rank - extra) * base + 1
  end if

  if (int(Ni,int64)*int(Nj,int64)*int(local_nk,int64) > 2147483647_int64) then
    if (my_rank == 0) write(*,*) 'ERROR: per-rank element count exceeds MPI INT_MAX. Increase nranks.'
    call MPI_Abort(MPI_COMM_WORLD, 1, ierr); stop
  end if

  allocate(buf(2, Ni/2+1, Nj, local_nk))
  buf = 0.0_rp

  real_bytes = storage_size(1.0_rp) / 8
  call MPI_Type_vector(Nj*local_nk, Ni, Ni+2, MPI_REAL, mem_type, ierr)
  call MPI_Type_commit(mem_type, ierr)

  offset = int(k_start-1, MPI_OFFSET_KIND) * int(Nj, MPI_OFFSET_KIND) &
         * int(Ni, MPI_OFFSET_KIND) * int(real_bytes, MPI_OFFSET_KIND)
  call MPI_File_set_view(fh, offset, MPI_REAL, MPI_REAL, &
                         'native', MPI_INFO_NULL, ierr)
  call MPI_File_read_all(fh, buf, 1, mem_type, mpi_status, ierr)
  call MPI_Type_free(mem_type, ierr)
  call MPI_File_close(fh, ierr)

  call h5open_f(hdferr)

  call h5pcreate_f(H5P_FILE_ACCESS_F, fapl_id, hdferr)
  call h5pset_fapl_mpio_f(fapl_id, MPI_COMM_WORLD, MPI_INFO_NULL, hdferr)
  call h5pset_coll_metadata_write_f(fapl_id, .true., hdferr)

  call h5fcreate_f(trim(output_file), H5F_ACC_TRUNC_F, file_id, hdferr, &
                   access_prp=fapl_id)
  if (hdferr < 0) then
    if (my_rank == 0) write(*,*) 'ERROR: h5fcreate_f failed for: ', trim(output_file)
    call MPI_Abort(MPI_COMM_WORLD, 1, ierr); stop
  end if
  call h5pclose_f(fapl_id, hdferr)

  call h5pcreate_f(H5P_DATASET_XFER_F, dxpl_id, hdferr)
  call h5pset_dxpl_mpio_f(dxpl_id, H5FD_MPIO_COLLECTIVE_F, hdferr)

  ! Compound type {r,i} byte-identical to Fortran complex(real32).
  rs_size = int(real_bytes, size_t)
  call h5tcreate_f(H5T_COMPOUND_F, 2*rs_size, complex_tid, hdferr)
  call h5tinsert_f(complex_tid, 'r', 0_size_t, H5T_NATIVE_REAL, hdferr)
  call h5tinsert_f(complex_tid, 'i', rs_size,  H5T_NATIVE_REAL, hdferr)

  ds_dims = [int(Ni/2+1, hsize_t), int(Nj, hsize_t), int(Nk, hsize_t)]
  call h5screate_simple_f(3, ds_dims, fspace_id, hdferr)
  call h5dcreate_f(file_id, trim(dataset_name), complex_tid, fspace_id, dset_id, hdferr)
  if (hdferr < 0) then
    if (my_rank == 0) write(*,*) 'ERROR: h5dcreate_f failed'
    call MPI_Abort(MPI_COMM_WORLD, 1, ierr); stop
  end if

  mem_dims  = [int(Ni/2+1, hsize_t), int(Nj, hsize_t), int(local_nk, hsize_t)]
  h5_offset = [0_hsize_t, 0_hsize_t, int(k_start-1, hsize_t)]
  call h5screate_simple_f(3, mem_dims, mspace_id, hdferr)
  call h5sselect_hyperslab_f(fspace_id, H5S_SELECT_SET_F, h5_offset, mem_dims, hdferr)
  call h5dwrite_f(dset_id, complex_tid, buf, mem_dims, hdferr, &
                  mspace_id, fspace_id, dxpl_id)
  if (hdferr < 0) then
    if (my_rank == 0) write(*,*) 'ERROR: h5dwrite_f failed'
    call MPI_Abort(MPI_COMM_WORLD, 1, ierr); stop
  end if

  call h5sclose_f(mspace_id,  hdferr)
  call h5sclose_f(fspace_id,  hdferr)
  call h5dclose_f(dset_id,    hdferr)
  call h5tclose_f(complex_tid,hdferr)
  call h5pclose_f(dxpl_id,    hdferr)
  call h5fclose_f(file_id,    hdferr)
  call h5close_f(hdferr)

  deallocate(buf)
end subroutine convert_sp
