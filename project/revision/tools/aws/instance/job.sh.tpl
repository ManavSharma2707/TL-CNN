#!/bin/bash
# EC2 user-data of one notebook run (rendered by awsctl.py launch; the double-underscore markers are filled there, the secrets only
# at launch time). Flow: fetch the pushed notebook + the Kaggle inputs + the previous output (resume), run the notebook
# unchanged, publish the new output as a private Kaggle dataset, power off (shutdown behaviour = terminate).
# Progress goes to the serial console (aws ec2 get-console-output). A watchdog powers the box off after __WATCHDOG_MIN__ min.
exec > >(tee -a /var/log/job.log >/dev/console) 2>&1
set -u
# The Kaggle token is NOT in this script: it is read from SSM Parameter Store (SecureString) with the instance role,
# handed to one command at a time through its environment, never echoed, never traced (shell tracing is off).
export KAGGLE_USERNAME='__KAGGLE_USER__' AWS_DEFAULT_REGION='__REGION__'
TOKEN_PARAM='__TOKEN_PARAM__'
export REVCORE_COMPUTE_ENV=aws REVCORE_INSTANCE_TYPE='__INSTANCE_TYPE__'
export HOME=/root DEBIAN_FRONTEND=noninteractive
say() { echo "[job $(date -u +%H:%M:%S)] $*"; }
shutdown -h +__WATCHDOG_MIN__ 'watchdog' >/dev/null 2>&1
say "start; watchdog in __WATCHDOG_MIN__ min"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

# the AMI keeps PyTorch in a venv/conda env whose location differs between AMI builds: use the first interpreter that has
# torch with CUDA; otherwise install the Kaggle-matching wheels (torch 2.11 / cu128) into a fresh venv
ls /opt /opt/*/bin 2>/dev/null | head -40 | sed 's/^/[ami] /'
PY=""
for c in /opt/pytorch/bin/python /opt/conda/bin/python /opt/conda/envs/*/bin/python /opt/*/bin/python /usr/bin/python3; do
  [ -x "$c" ] && "$c" -c 'import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)' 2>/dev/null && { PY="$c"; break; }
done
if [ -n "$PY" ]; then
  say "torch interpreter: $PY"; $PY -m venv --system-site-packages /opt/venv && PY=/opt/venv/bin/python
else
  say "no interpreter with torch+cuda on the AMI: installing torch 2.11 / cu128"
  python3 -m venv /opt/venv && PY=/opt/venv/bin/python
  $PY -m pip install -q 'torch==2.11.*' 'torchvision==0.26.*' --index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -3
fi
$PY -c 'import torch,sys;print("torch",torch.__version__,"cuda",torch.cuda.is_available(),"py",sys.version.split()[0])'
apt-get install -y -qq ffmpeg >/dev/null 2>&1; say "ffmpeg: $(ffmpeg -version | head -1)"
$PY -m pip install -q kaggle nbconvert ipykernel 'timm==1.0.29' 'scipy==1.16.3' 'scikit-learn==1.6.1' 'pandas==2.3.3' \
  'numpy==2.1.3' 'pillow==12.3.0' 'opencv-python-headless>=4.14,<4.15' boto3 2>&1 | tail -3
tok() { $PY -c "import boto3,sys;sys.stdout.write(boto3.client('ssm').get_parameter(Name=sys.argv[1],WithDecryption=True)['Parameter']['Value'])" "$TOKEN_PARAM"; }
KG() { KAGGLE_API_TOKEN="$(tok)" /opt/venv/bin/kaggle "$@"; }
publish() {  # $1 = dataset slug, $2 = directory
  ( cd "$2" && printf '{"title": "%s", "id": "__KAGGLE_USER__/%s", "licenses": [{"name": "CC0-1.0"}]}' "$1" "$1" > dataset-metadata.json &&
    { KG datasets create -p "$2" -r zip -q || KG datasets version -p "$2" -m "aws run" -r zip -q; } )
}
tok >/dev/null 2>&1 && say "token parameter readable" || { say "FAILED: token parameter not readable (role/parameter)"; sleep 600; shutdown -h now; }

mkdir -p /kaggle/input /kaggle/working && cd /kaggle/working
for d in __DATASETS__; do
  say "dataset $d"; KG datasets download -d "$d" -p "/kaggle/input/${d#*/}" --unzip -q || { say "FAILED dataset $d"; FAIL=1; }
done
RK='__RESUME_KERNEL__'
if [ -n "$RK" ]; then
  say "previous output of $RK"
  KG kernels output "$RK" -p "/kaggle/input/${RK#*/}" -q || { say "FAILED resume output"; FAIL=1; }
fi
KG kernels pull "__KERNEL__" -p /nb -m >/dev/null || { say "FAILED notebook pull"; FAIL=1; }
du -sh /kaggle/input/* | sed 's/^/[inputs] /'
[ "${FAIL:-0}" = 1 ] && { say "inputs missing; powering off in 20 min so the log can be read"; sleep 1200; shutdown -h now; }

# spot interruption notice (2 min): best effort publish of the small result files only, so the progress record survives
( while true; do sleep 5
    t=$(curl -s -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' http://169.254.169.254/latest/api/token)
    c=$(curl -s -o /dev/null -w '%{http_code}' -H "X-aws-ec2-metadata-token: $t" http://169.254.169.254/latest/meta-data/spot/instance-action)
    if [ "$c" = 200 ]; then say "SPOT INTERRUPTION NOTICE"; mkdir -p /partial && cp /kaggle/working/run_log.txt /partial/ 2>/dev/null
      publish '__OUT_SLUG__-partial' /partial; break; fi
  done ) &
# keep the console informed: last run-log line every 5 minutes
( while true; do sleep 300; echo "[progress $(date -u +%H:%M)] $(tail -n 1 /kaggle/working/run_log.txt 2>/dev/null | cut -c1-200)"; done ) &
say "running the notebook"
cd /nb && $PY -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 \
  --output /nb/executed.ipynb /nb/*.ipynb 2>&1 | tail -5
say "notebook finished: $(grep -E 'SUMMARY' /kaggle/working/run_log.txt | tail -1)"

rm -rf /kaggle/working/revcore_src /kaggle/working/work
say "publishing __OUT_SLUG__ ($(du -sh /kaggle/working | cut -f1))"
if publish '__OUT_SLUG__' /kaggle/working; then
  say "PUBLISHED __OUT_SLUG__"; shutdown -h now
else
  say "PUBLISH FAILED: instance stays up until the watchdog; results are only on this disk"
fi
