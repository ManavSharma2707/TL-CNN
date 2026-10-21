#!/bin/bash
# EC2 user-data of one notebook run (rendered by awsctl.py launch; the double-underscore markers are filled there, the secrets only
# at launch time). Flow: fetch the pushed notebook + the Kaggle inputs + the previous output (resume), run the notebook
# unchanged, publish the new output as a private Kaggle dataset, power off (shutdown behaviour = terminate).
# Progress goes to the serial console (aws ec2 get-console-output). A watchdog powers the box off after __WATCHDOG_MIN__ min.
exec > >(tee -a /var/log/job.log >/dev/console) 2>&1
set -u
export KAGGLE_API_TOKEN='__KAGGLE_TOKEN__'
export KAGGLE_USERNAME='__KAGGLE_USER__'
export REVCORE_COMPUTE_ENV=aws REVCORE_INSTANCE_TYPE='__INSTANCE_TYPE__'
export HOME=/root DEBIAN_FRONTEND=noninteractive
say() { echo "[job $(date -u +%H:%M:%S)] $*"; }
shutdown -h +__WATCHDOG_MIN__ 'watchdog' >/dev/null 2>&1
say "start; watchdog in __WATCHDOG_MIN__ min"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

PY=$(command -v /opt/pytorch/bin/python || command -v python3)
$PY -m venv --system-site-packages /opt/venv && PY=/opt/venv/bin/python
$PY -c 'import torch,sys;print("torch",torch.__version__,"cuda",torch.cuda.is_available(),"py",sys.version.split()[0])'
apt-get install -y -qq ffmpeg >/dev/null 2>&1; say "ffmpeg: $(ffmpeg -version | head -1)"
$PY -m pip install -q kaggle nbconvert ipykernel 'timm==1.0.29' 'scipy==1.16.3' 'scikit-learn==1.6.1' 'pandas==2.3.3' \
  'numpy==2.1.3' 'pillow==12.3.0' 'opencv-python-headless>=4.14,<4.15' 2>&1 | tail -3
KG=/opt/venv/bin/kaggle

mkdir -p /kaggle/input /kaggle/working && cd /kaggle/working
for d in __DATASETS__; do
  say "dataset $d"; $KG datasets download -d "$d" -p "/kaggle/input/${d#*/}" --unzip -q || { say "FAILED dataset $d"; FAIL=1; }
done
RK='__RESUME_KERNEL__'
if [ -n "$RK" ]; then
  say "previous output of $RK"
  $KG kernels output "$RK" -p "/kaggle/input/${RK#*/}" -q || { say "FAILED resume output"; FAIL=1; }
fi
$KG kernels pull "__KERNEL__" -p /nb -m >/dev/null || { say "FAILED notebook pull"; FAIL=1; }
du -sh /kaggle/input/* | sed 's/^/[inputs] /'
[ "${FAIL:-0}" = 1 ] && { say "inputs missing; powering off in 20 min so the log can be read"; sleep 1200; shutdown -h now; }

# keep the console informed: last run-log line every 5 minutes
( while true; do sleep 300; echo "[progress $(date -u +%H:%M)] $(tail -n 1 /kaggle/working/run_log.txt 2>/dev/null | cut -c1-200)"; done ) &
say "running the notebook"
cd /nb && $PY -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 \
  --output /nb/executed.ipynb /nb/*.ipynb 2>&1 | tail -5
say "notebook finished: $(grep -E 'SUMMARY' /kaggle/working/run_log.txt | tail -1)"

rm -rf /kaggle/working/revcore_src /kaggle/working/work; cd /kaggle/working
cat > dataset-metadata.json <<EOF
{"title": "__OUT_TITLE__", "id": "__KAGGLE_USER__/__OUT_SLUG__", "licenses": [{"name": "CC0-1.0"}]}
EOF
say "publishing __OUT_SLUG__ ($(du -sh /kaggle/working | cut -f1))"
if $KG datasets create -p /kaggle/working -r zip -q || $KG datasets version -p /kaggle/working -m "aws run" -r zip -q; then
  say "PUBLISHED __OUT_SLUG__"; shutdown -h now
else
  say "PUBLISH FAILED: instance stays up until the watchdog; copy /kaggle/working by hand"
fi
