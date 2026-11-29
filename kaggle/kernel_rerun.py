"""
Kaggle GPU kernel: rerun the ResNet-50 seed-42 pair (baseline, lambda=1).

Inputs (attached datasets):
  - <user>/cxr-rerun-bundle : code.tar.gz (repo subset + fingerprint) and processed.tar
  - sunghyunjun/vinbigdata-1024-jpg-dataset : raw JPGs, used only for verification

Steps: unpack -> link raw JPGs -> verify train/val/test content and compare the
fingerprint with the local one (abort on any failure) -> train + evaluate both
arms on the same GPU. Outputs go to /kaggle/working/runs.
"""
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

RUN_JOBS_SH = r'''#!/usr/bin/env bash
# Run a queue of jobs sequentially on one GPU (pass the GPU via CUDA_VISIBLE_DEVICES).
#   bash outputs/rerun/run_jobs.sh JOB [JOB ...]
# JOB = name:config_src:seed[:mask[:activation]]
#   e.g. r50_l1_s44:configs/resnet50_location.yaml:44
#        r50_l1_majority_s44:configs/resnet50_location.yaml:44:majority:softplus
# Each job: train (resumable) -> cls test -> Grad-CAM -> occlusion+box occlusion.
set -euo pipefail
cd "$(dirname "$0")/../.."
P=${PYTHON:-.venv/bin/python}
ROOT=${RUN_ROOT:-outputs/rerun/runs}
GEN=outputs/gen_configs
mkdir -p "$GEN" "$ROOT"
[[ -f $GEN/default.yaml ]] || cp configs/default.yaml "$GEN/default.yaml"

if [[ ${1:-} != --one ]]; then
  # Queue mode: run each job in its own process so one failure does not stop the rest.
  status=0
  for job in "$@"; do
    bash "$0" --one "$job" || { echo "JOB FAILED: $job"; status=1; }
  done
  echo "QUEUE DONE $(date -Is) status=$status"
  exit $status
fi

for job in "$2"; do
  IFS=: read -r name src seed mask act <<<"$job"
  cfg=$GEN/$name.yaml
  {
    cat "$src"; echo
    echo "seed: $seed"
  } > "$cfg"
  if [[ -n ${mask:-} ]]; then
    $P - "$cfg" "$mask" "${act:-softplus}" <<'EOF'
import sys, yaml
path, mask, act = sys.argv[1:]
cfg = yaml.safe_load(open(path))
cfg["localization_loss"]["mask"] = mask
cfg["localization_loss"]["activation"] = act
yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)
EOF
  fi
  d=$ROOT/$name
  mkdir -p "$d"
  cp "$cfg" "$d/config.yaml"
  echo "=== [$name] gpu=${CUDA_VISIBLE_DEVICES:-default} $(date -Is)" | tee -a "$d/timing.log"
  if [[ ! -f $d/train.done ]]; then
    resume=()
    [[ -f $d/ckpt/last.pt ]] && resume=(--resume "$d/ckpt/last.pt")
    $P scripts/train.py --config "$cfg" --checkpoint-dir "$d/ckpt" --result-dir "$d/res" "${resume[@]}" > "$d/train.log" 2>&1
    touch "$d/train.done"; echo "train done $(date -Is)" >> "$d/timing.log"
  fi
  if [[ ! -f $d/cls.done ]]; then
    $P scripts/evaluate.py --config "$cfg" --checkpoint "$d/ckpt/best.pt" --output-dir "$d/cls_test" --split test > "$d/cls.log" 2>&1
    touch "$d/cls.done"; echo "cls done $(date -Is)" >> "$d/timing.log"
  fi
  for m in gradcam occlusion; do
    if [[ ! -f $d/loc_$m.done ]]; then
      extra=()
      [[ $m == occlusion ]] && extra=(--box-occlusion)
      $P scripts/evaluate_localization.py --config "$cfg" --checkpoint "$d/ckpt/best.pt" \
        --output-dir "$d/loc_test_$m" --split test --test-only --iou-threshold 0.30 --method $m "${extra[@]}" > "$d/loc_$m.log" 2>&1
      touch "$d/loc_$m.done"; echo "$m done $(date -Is)" >> "$d/timing.log"
    fi
  done
  rm -f "$d/ckpt/last.pt"
  echo "JOB OK: $name"
done
'''

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/kaggle/tmp")
REPO = TMP / "repo"


def sh(cmd, **kw):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, **kw)


def find_one(pattern):
    hits = sorted(INPUT.rglob(pattern))
    if not hits:
        raise FileNotFoundError(f"{pattern} not found under {INPUT}")
    return hits[0]


def unpack(name, target):
    """The bundle file may arrive as-is, or already extracted by Kaggle."""
    hits = sorted(INPUT.rglob(name))
    if hits and hits[0].is_file():
        with tarfile.open(hits[0]) as archive:
            archive.extractall(target)
        return True
    return False


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    if not unpack("code.tar.gz", TMP):
        shutil.copytree(find_one("verify_dataset_content.py").parents[1], REPO)
    sh(f"chmod -R u+w {REPO}")  # files copied from /kaggle/input are read-only
    data_dir = REPO / "data"
    if not unpack("processed.tar", data_dir):
        os.symlink(find_one("consensus_v1_224").parent, data_dir / "processed")

    raw_train = next(p for p in INPUT.rglob("train") if p.is_dir() and any(p.glob("*.jpg")))
    raw_root = raw_train.parent
    for split in ("train", "test"):
        link = data_dir / "raw" / split
        if not link.exists():
            os.symlink(raw_root / split, link)

    (REPO / "outputs" / "rerun").mkdir(parents=True, exist_ok=True)
    (REPO / "outputs" / "rerun" / "run_jobs.sh").write_text(RUN_JOBS_SH)
    runs = WORK / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    (REPO / "outputs" / "rerun" / "runs").parent.mkdir(parents=True, exist_ok=True)
    if not (REPO / "outputs" / "rerun" / "runs").exists():
        os.symlink(runs, REPO / "outputs" / "rerun" / "runs")

    py = sys.executable
    diag = subprocess.run(
        f"ls -l /dev/nvidia* 2>&1; env | grep -iE 'cuda|nvidia|accelerator' ; "
        f"{py} -c 'import torch;print(torch.__version__, torch.cuda.is_available())'",
        shell=True, capture_output=True, text=True)
    print("GPU DIAG:\n" + diag.stdout + diag.stderr, flush=True)
    if "True" not in diag.stdout.splitlines()[-1:][0] if diag.stdout.strip() else True:
        raise SystemExit("NO GPU ATTACHED - aborting before any work")
    sh("nvidia-smi | tee /kaggle/working/nvidia-smi.txt")
    env_info = subprocess.run(
        [py, "-c", "import torch,torchvision,json;print(json.dumps({'torch':torch.__version__,"
         "'torchvision':torchvision.__version__,'cuda':torch.version.cuda,"
         "'gpu':torch.cuda.get_device_name(0),'cudnn':torch.backends.cudnn.version()}))"],
        capture_output=True, text=True, check=True).stdout
    (WORK / "environment.json").write_text(env_info)
    print(env_info)
    subprocess.run(f"{py} -m pip install -q grad-cam iterative-stratification==0.1.9", shell=True)

    # Gate: content verification + identical fingerprint to the local preprocessed data.
    sh(f"{py} scripts/verify_dataset_content.py --config configs/default.yaml "
       f"--output /kaggle/working/fingerprint_kaggle.json "
       f"--compare outputs/fingerprints/local.json 2>&1 | tee /kaggle/working/verify.log; "
       f"exit ${{PIPESTATUS[0]}}", cwd=REPO, executable="/bin/bash")

    # Two queues in parallel, one per T4. Each seed's base/L arms share the GPU type.
    queues = {
        "0": ["r50dil_base_s44:configs/ext/r50dil_base_s44.yaml:44",
              "vit_gap_base_s44:configs/vit_gap_baseline.yaml:44"],
        "1": ["r50dil_l1_s44:configs/ext/r50dil_l1_s44.yaml:44",
              "vit_gap_l1_s44:configs/vit_gap_location.yaml:44"],
    }
    procs = []
    for gpu, jobs in queues.items():
        log = open(WORK / f"queue_gpu{gpu}.log", "w")
        procs.append(subprocess.Popen(
            ["bash", "outputs/rerun/run_jobs.sh", *jobs], cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHON": py, "CUDA_VISIBLE_DEVICES": gpu, "RUN_ROOT": str(runs)}))
    codes = [p.wait() for p in procs]
    for gpu in queues:
        print(f"--- queue_gpu{gpu}.log tail"); print((WORK / f"queue_gpu{gpu}.log").read_text()[-3000:])
    if any(codes):
        raise SystemExit(f"queue exit codes: {codes}")
    print(json.dumps(sorted(str(p.relative_to(WORK)) for p in WORK.rglob("*.json"))[:50], indent=1))


if __name__ == "__main__":
    main()
