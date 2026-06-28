# Makefile for fftw2hdf
#
# Set HDF5_DIR to your parallel HDF5 installation prefix.
# On cluster with modules:  module load hdf5/parallel
#   then HDF5_DIR=$(h5pfc --showconfig 2>/dev/null | grep "Installation point" | awk '{print $NF}')
#   or just:  mpif90 $(h5pfc -show | sed 's/^[^ ]* //')  (use h5pfc as the wrapper)
#
# On Lustre: before running set stripe count to match your OST count (not nranks):
#   lfs setstripe -c <ost_count> field.h5
#   Consult your cluster documentation for the appropriate OST count.

MPIFC     ?= mpif90
FC_FLAGS   = -O2 -Wall -Wextra

# Ubuntu libhdf5-openmpi-dev paths (adjust for cluster module load)
HDF5_INC  = -I/usr/include/hdf5/openmpi
HDF5_LIBS = -L/usr/lib/x86_64-linux-gnu/hdf5/openmpi -lhdf5_fortran -lhdf5

EXE = fftw2hdf
SRC = fftw2hdf.f90

.PHONY: all clean test

all: $(EXE)

$(EXE): $(SRC)
	$(MPIFC) $(FC_FLAGS) $(HDF5_INC) -o $@ $< $(HDF5_LIBS)

# Convenience: compile then run the Python round-trip test
test: $(EXE)
	python3 test_roundtrip.py

clean:
	rm -f $(EXE) *.mod *.o
