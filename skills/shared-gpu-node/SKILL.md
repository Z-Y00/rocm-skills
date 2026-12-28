---
name: shared-gpu-node
description: Practices for a coding agent that runs GPU work on a shared remote node over ssh (benchmarks, tests, training proxies in a docker container) - background runs under gpulock, container mounts, compile checks before queueing, copying over flaky links, snap docker paths, and what never to do to other users' processes. Use together with the gpu-lock skill whenever GPU commands run on a remote multi-user node.
---

# Working on a shared remote GPU node

The locking rules themselves are in the **gpu-lock** skill (`gpulock`, installed from
[lhzhang333/gpulock](https://github.com/lhzhang333/gpulock) by this repo's `install.sh`). These are
the practices around it, learned running kernel campaigns and training proxies over ssh.

- **Background + lock + timeout.** Run
  `ssh node '~/.local/bin/gpulock run -g 0 -n "<what>" -- docker exec -e HSA_COREDUMP_PATTERN=/dev/null <ctr> timeout 900 <cmd> > <log> 2>&1; echo EXIT $?'`
  in the background, then poll the log in windows of at most 15 minutes. Tell the user who holds or
  waits for the GPU while you wait (`gpulock status`). Read every `REMINDER` line in the output.
- **Check the container's mounts first**
  (`docker inspect -f '{{range .Mounts}}{{.Source}} -> {{.Destination}}{{println}}{{end}}' <ctr>`).
  A host path that is not mounted fails only after the lock is acquired, wasting everyone's queue
  time. Put scripts and data under a mounted directory.
- **Compile-check before queueing.** Kernels that compile without a GPU (e.g. FlyDSL
  `FLYDSL_COMPILE_ONLY=1 FLYDSL_COMPILE_ARCH=<gfx>`) should be checked in the container with
  `HIP_VISIBLE_DEVICES=` first, so the GPU slot is spent on measuring, not on a typo.
- **Keep runs short and separate.** One `gpulock run` per measurement; warm compile caches (a
  second run of a training proxy can take a third of the first's time), so split long series.
- **Flaky links.** Copy with `rsync --partial --append-verify` in a retry loop and compare
  `md5sum` on both ends; plain `scp` of tens of MB can drop repeatedly. A transient
  `Permission denied (publickey)` on a healthy node is worth one retry before assuming lost access.
- **snap docker** cannot read hidden directories or `/tmp` on the host: use non-hidden paths
  under `$HOME`. Watch free space on NFS homes.
- **Disable GPU core dumps.** A GPU memory fault (`HSA_STATUS_ERROR_EXCEPTION`) makes ROCm write a GPU core file
  per faulting process into the working directory, about 1 GB each on large-HBM GPUs. One faulting multi-GPU
  benchmark wrote ~416 GB and filled a shared node's root disk. Pass `-e HSA_COREDUMP_PATTERN=/dev/null` to
  every `docker exec` / `docker run` that touches a GPU (by default, in every job script, not only after a
  crash), and `ulimit -c 0` for CPU core files. Check `df -h /`
  before long series, and remove `gpucore.*.gpu` files a crashed run left behind; they are root-owned when
  written in a container, so delete them through `docker exec <ctr> rm`.
- **Never `pkill -f <pattern>`** on a shared node: patterns easily match your own ssh session or
  other users' jobs. Kill by PID, and only your own processes. Never reset a GPU. The same trap hides in
  `for p in $(pgrep -f "<job script>"); do kill $p; done` run through `ssh node '...'`: the remote
  `bash -c` command line contains the pattern too, so the loop kills its own session halfway. Look the
  PIDs up first (`ps -u $USER -o pid,cmd`, `gpulock status`), then kill those exact PIDs in a second command.
  To cancel a job still queued in gpulock, kill its job script and its `gpulock run` process (both yours),
  then check `gpulock status`.
- `__pycache__` written by root inside a container cannot be deleted from the host; it is
  harmless (Python recompiles when the source is newer).
- **Never change sources a running job imports.** Copying edited files into a checkout while a benchmark from that
  checkout runs can corrupt it: JIT frameworks (FlyDSL, Triton) trace and cache kernels lazily, mid-run, from the
  files on disk. Stage the next round's files only after the previous job ended.
- **Commit accepted rounds on the node's checkout too.** If accepted code exists there only as uncommitted
  changes, a later `git checkout -- <file>` to roll back a failed round silently drops it; verify the node's file
  against the local branch (md5) before each run.
- **Access windows.** `kex_exchange_identification: banner line 0: Not allowed at this time` means the node's
  reservation window ended (not a transient error); detached jobs may or may not finish, so record what was queued
  and how to read its results later. Other users' multi-GPU jobs simply queue ahead of yours under gpulock.
- **Results from a shared node are noisy.** Compare A and B in the same session (interleaved
  A B A B), not across sessions; a step-time difference below ~1 % between sessions is noise.
