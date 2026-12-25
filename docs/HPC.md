# Running the study on a GPU machine or a cluster

You need one NVIDIA GPU with about 6 GB free, 8 CPU cores, and about 20 GB of disk space. An account with internet access is needed for the setup and the download.

## 1. Download the dataset (7.1 GB)

```bash
bash hpc/download.sh
```

This also checks the file. If the connection breaks, run it again and it continues. The ZIP is never unpacked.

## 2. One-time setup (10 to 20 minutes)

```bash
bash hpc/setup_env.sh
```

This makes a Python environment in `.venv`, installs PyTorch and the other packages, and runs all tests. The last test runs the whole study on made-up data, on the GPU if there is one. At the end, `stepahead check` lists what is ready.

If `python3` is older than 3.10, load a newer one first (`module avail python`, then for example `module load python/3.11`).

## 3. Start the study

On a machine you are logged in to, including a JupyterLab terminal:

```bash
bash hpc/run_here.sh
```

It runs in the background, so you can close the browser tab. In a JupyterLab or Open OnDemand session, the study stops when the session's time runs out. Start a new session and run the same command again: it continues where it stopped.

On a SLURM cluster, from the project folder:

```bash
sbatch hpc/run.sbatch
```

If your cluster needs a partition or an account, fill in the two lines at the top of `hpc/run.sbatch`.

For a first look with roughly a tenth of the work, put `CONFIG=configs/quick.yaml` in front of either command.

## 4. Follow it

```bash
tail -f logs/main-*.out
```

The run has five stages: preparing the recordings, looking for shortcuts, the dataset authors' method, training, and scoring. Training prints `[n/30]` after each unit, with an estimate of the time left.

## 5. Results

The run ends by writing `results_main.zip` in the project folder: tables, figures, `RESULTS.md`, `demo.html` and the ONNX file. It holds no recordings and no predictions for single movements.

`demo.html` contains three 32-second clips of one participant's motion and muscle signals from the public dataset (CC BY 4.0), with the citation on the page.

## If something goes wrong

| What you see | What to do |
|---|---|
| `This session ... has no GPU` | Close the session and start a new one with 1 GPU. The setup and the download are kept. |
| `PyTorch ... cannot use this machine's GPU` | The GPU driver is older than PyTorch expects: `TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash hpc/setup_env.sh` |
| `A worker process was stopped, most likely because memory ran out` | `PREPARE_WORKERS=2 bash hpc/run_here.sh` |
| `CUDA out of memory`, or `A training process was stopped` | `WORKERS=1 bash hpc/run_here.sh` |
| `... units failed` | Run the same command once more. If they fail again, send the last 60 lines of the log. |
| The run stopped for any other reason | Send the last 40 lines: `tail -n 40 logs/main-*.out` |

To write the tables, figures and the ZIP again from the finished networks (about a minute): `.venv/bin/stepahead run --stages score`

Starting again never repeats finished work. If the settings or the training code changed, the earlier results folder is renamed and kept.
