# Model Essence Extractor (MEssE)

Trains an AI emulator **online**, inside a running km-scale ICON simulation: a ComIn plugin takes
ICON's fields from GPU memory at every sample step, trains a FieldSpaceNN model on them, and writes
its forecast back into ICON. No training data is written to disk.

The model (`messe/reconstructor_forecaster`) has a **reconstructor**, an autoencoder that compresses
the field on ICON's native grid, and a **forecaster** that predicts the next latent state, helped by a
replay buffer and a key/value memory of earlier states.

# Layout

ICON, FieldSpaceNN and MEssE sit side by side in one folder:

```text
<root>/
├── ICON/                       # made by MEssE/scripts/build_env_gpu.sh
│   ├── src_code/icon-model/    # ICON source, with ComIn and YAC
│   ├── build_dir/              # the ICON build; experiments in build_dir/experiments/<EXP>/
│   └── py_env/                 # Python env used by ICON's ComIn plugin (torch, mpi4py, messe, fieldspacenn)
├── FieldSpaceNN/               # the model library: https://github.com/liuquan18/FieldSpaceNN, branch icon_neighbours
└── MEssE/                      # this repository
    ├── messe/
    │   ├── common_utils/               # ICON boundary, nested grids, moving cells between ranks, training helpers
    │   └── reconstructor_forecaster/   # the ComIn plugin (plugin.py), the model and its online training
    ├── config/
    │   ├── fieldspace_rf_r2b8_uas.yaml       # model and training settings
    │   ├── amip-aes_R2B8_gpu_uas.config      # ICON experiment: monthly chunks with restarts
    │   └── amip-aes_R2B8_gpu.config          # ICON experiment: one short run
    ├── scripts/                # build the environment, submit a run, clean restarts, start the monitor
    ├── monitor/                # web monitor of a run's log
    └── tests/                  # pytest, CPU only
```

# Workflow

## 1. Set up (once)

```bash
mkdir <root> && cd <root>
git clone https://github.com/liuquan18/MEssE.git
git clone -b icon_neighbours https://github.com/liuquan18/FieldSpaceNN.git
mkdir ICON
MEssE/scripts/build_env_gpu.sh $PWD/ICON
```

`build_env_gpu.sh` builds ICON (GPU, with ComIn and YAC) and `ICON/py_env`, and installs MEssE and
FieldSpaceNN into it as editable packages, so code changes take effect without reinstalling.
Then set `MESSE_ROOT` in `MEssE/config/*.config` to your `<root>`.

## 2. Run

```bash
cd <root>/MEssE
./scripts/run_icon_gpu.sh ../ICON config/amip-aes_R2B8_gpu_uas.config \
    messe/reconstructor_forecaster/plugin.py <levante_account> <EXP> [NODES] [KEY=VALUE ...]
```

The script creates the experiment with ICON's mkexp and submits it. `KEY=VALUE` overrides mkexp
settings, e.g. `jobs.run.time_limit=00:30:00`. Each monthly chunk submits the next one.

Everything goes to `ICON/build_dir/experiments/<EXP>/`:

| folder | content |
|---|---|
| `log/` | the job logs, with the plugin's training lines |
| `work/run_<start>-<end>/` | ICON's output of each chunk |
| `work/messe_state/` | the latest weights (`fieldspace_rf_online.pt`, daily) and the restart states (`rf_<time>.pt`, monthly) |

If a chunk fails, rerun it with `cd ICON/build_dir/experiments/<EXP>/scripts && sbatch <EXP>.run`;
it continues from the last ICON restart and the plugin's state of that time.

## 3. Monitor

```bash
./scripts/monitor.sh <log_file> <port>    # then open http://localhost:<port>
```

## 4. Test

```bash
../ICON/py_env/bin/python -m pytest tests
```

The tests need no ICON, MPI or GPU.
