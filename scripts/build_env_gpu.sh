#!/usr/bin/env bash
set -euo pipefail
set -o noclobber
#set -x
IFS=$'\n\t'

require() { command -v "$1" >/dev/null || { echo "Missing: $1"; exit 1; }; }
require git
require make

# require one argument
if [[ $# -ne 1 ]]; then
    echo "Usage: $0 <directory_where_you_want_to_setup_your_env>" >&2
    exit 1
fi

BASE_DIR="$1"
# check directory exists
if [[ ! -d "$BASE_DIR" ]]; then
    echo "Error: directory does not exist: $BASE_DIR" >&2
    exit 1
fi


SRC_DIR=$BASE_DIR/src_code
BUILD_DIR=$BASE_DIR/build_dir
PY_ENV_DIR=$BASE_DIR/py_env

mkdir -p $SRC_DIR $BUILD_DIR $PY_ENV_DIR

# python module on levante
PY_BIN="/sw/spack-levante/miniforge3-24.11.3-2-Linux-x86_64-rf4err/bin/python"
$PY_BIN -m venv $PY_ENV_DIR
source $PY_ENV_DIR/bin/activate

pip install --upgrade pip
pip install setuptools wheel pumpy pandas cython numpy pyyaml isodate matplotlib netcdf4 xarray torch cartopy cupy-cuda12x flax healpy scipy Flask
pip install --upgrade "jax[cuda13]"


# clone the repositories
ICON_DIR_NAME=icon-model
git clone --recursive https://git.gitlab.dkrz.de/icon/icon-model.git $SRC_DIR/$ICON_DIR_NAME


# out-of-source build for icon, directly in build_dir (experiments go to build_dir/experiments)
ICON_BUILD_DIR=$BUILD_DIR
pushd $ICON_BUILD_DIR
$SRC_DIR/$ICON_DIR_NAME/config/dkrz/levante.gpu.nvhpc-24.7 --enable-comin --enable-yac --disable-quincy --disable-rte-rrtmgp --enable-bundled-python="comin,mtime"  --disable-silent-rules \
    PYTHON=$PY_ENV_DIR/bin/python3  

make -j $(nproc)

popd


# ===== Build YAC Python bindings =====
# ICON bundles YAC and YAXT in externals/ — reuse the same source.
YAC_SRC_DIR=$SRC_DIR/$ICON_DIR_NAME/externals/yac
YAXT_SRC_DIR=$SRC_DIR/$ICON_DIR_NAME/externals/yaxt
YAXT_BUILD_DIR=$BUILD_DIR/yaxt_python
YAXT_INST_DIR=$BASE_DIR/yaxt_inst
YAC_PY_BUILD_DIR=$BUILD_DIR/yac_python

# Use the exact same MPI and library paths as the ICON GPU build (nvhpc-24.7)
# so that the YAC Python bindings share the same MPI ABI as ICON at runtime.
NVHPC_ROOT=/sw/spack-levante/nvhpc-24.7-py26uc/Linux_x86_64/24.7
YAC_MPI_ROOT=${NVHPC_ROOT}/comm_libs/12.5/openmpi4/openmpi-4.1.5
YAC_CC=${YAC_MPI_ROOT}/bin/mpicc
YAC_FC=${YAC_MPI_ROOT}/bin/mpifort
FYAML_ROOT=/sw/spack-levante/libfyaml-0.7.12-fvbhgo
NETCDF_ROOT=/sw/spack-levante/netcdf-c-main-rpye7o

# mpi4py must be built from source linking nvhpc's libmpi.so (same ABI as ICON/YAC).
MPICC_WRAP_DIR=$(mktemp -d)
OMPI_COMPILE=$(${YAC_CC} --showme:compile)
OMPI_LINK=$(${YAC_CC} --showme:link)
cat > ${MPICC_WRAP_DIR}/mpicc << EOF
#!/bin/bash
exec gcc ${OMPI_COMPILE} ${OMPI_LINK} "\$@"
EOF
chmod +x ${MPICC_WRAP_DIR}/mpicc
MPICC=${MPICC_WRAP_DIR}/mpicc pip install --no-binary :all: --no-cache-dir mpi4py
rm -rf ${MPICC_WRAP_DIR}


# Build YAXT (YAC depends on it)
mkdir -p $YAXT_BUILD_DIR
pushd $YAXT_BUILD_DIR
test -f $YAXT_SRC_DIR/configure || (cd $YAXT_SRC_DIR && ./autogen.sh)
$YAXT_SRC_DIR/configure \
    CC=${YAC_CC} \
    FC=${YAC_FC} \
    --disable-mpi-checks \
    --without-regard-for-quality \
    --disable-silent-rules \
    --prefix=$YAXT_INST_DIR
make -j $(nproc)
make install
popd

# Build YAC with Python bindings, install into the venv
# --prefix=$PY_ENV_DIR places yac.so in venv site-packages → import yac works
mkdir -p $YAC_PY_BUILD_DIR
pushd $YAC_PY_BUILD_DIR
test -f $YAC_SRC_DIR/configure || (cd $YAC_SRC_DIR && ./autogen.sh)
$YAC_SRC_DIR/configure \
    CC=${YAC_CC} \
    FC=${YAC_FC} \
    --disable-mpi-checks \
    --disable-silent-rules \
    --enable-python-bindings \
    --with-fyaml-root=$FYAML_ROOT \
    --with-netcdf-root=$NETCDF_ROOT \
    --with-yaxt-root=$YAXT_INST_DIR \
    --prefix=$PY_ENV_DIR
make -j $(nproc)
make install
popd

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# MEssE (package `messe`) and FieldSpaceNN as editable installs: the plugins import
# `messe.*` and `fieldspacenn.*` through the env, and ICON's embedded Python reads them
# from the env's site-packages. FieldSpaceNN is expected next to MEssE, on a branch with
# ICON-grid support (icon_grids or one built on it).
FIELDSPACENN_DIR="$(cd "$SCRIPTS_DIR/../.." && pwd)/FieldSpaceNN"
if [[ ! -d "$FIELDSPACENN_DIR" ]]; then
    echo "Error: FieldSpaceNN not found at $FIELDSPACENN_DIR" >&2
    exit 1
fi
# --no-deps: FieldSpaceNN's own dependency list pins torch 2.4.0 (cu121), scipy, healpy, ...
# and would downgrade the env. These are the packages the plugins' FieldSpaceNN imports
# need that are not installed above.
pip install einops==0.8.0 hydra-core==1.3.2 omegaconf lightning==2.4.0 pytorch-lightning tqdm
pip install --no-deps --no-build-isolation -e "$SCRIPTS_DIR/.."
pip install --no-deps -e "$FIELDSPACENN_DIR"
python -c "import messe, fieldspacenn"


echo "Setup complete."
echo "The python environment is here: $PY_ENV_DIR"
