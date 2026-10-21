"""Shared helpers of the AWS tools (ARCHITECTURE section 8). Account-free: every setting comes from the git-ignored
`_private/aws/config.env`; nothing here knows an account id, a bucket name or a credential.

The AWS CLI is called through `Aws.run`, which is the single place that can be mocked in tests and the single place that
decides whether a call may happen: calls named in WRITE_VERBS need `allow_write=True`, which the commands only set after
`--go` (CLAUDE.md section 7)."""
import csv
import datetime
import json
import os
import statistics
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(os.path.dirname(REV))
PRIVATE = os.path.join(REPO, '_private', 'aws')
TAG_KEY, TAG_VALUE = 'Project', 'tlcnn-revision'

# read-only verbs; anything else is a write and needs allow_write
READ_PREFIXES = ('describe-', 'get-', 'list-', 'head-')
INSTANCE_VCPU = {'g4dn.xlarge': 4, 'g4dn.2xlarge': 8, 'g4dn.4xlarge': 16, 'g4dn.12xlarge': 48}
EBS_GB_MONTH_USD = 0.08           # gp3, us-east-1
IPV4_USD_H = 0.005               # public IPv4 address, per hour
EGRESS_USD_GB = 0.09              # internet egress beyond the 100 GB/month allowance (inbound is free)
DATA_OVERHEAD = 1.2               # S3, transfer, interrupted work (SCHEDULE section 6: add 15-20 %)


class WriteNotAllowed(RuntimeError):
    pass


def load_config(path=None):
    """KEY=VALUE lines (# comments). Required keys are checked by the commands that need them."""
    path = path or os.path.join(PRIVATE, 'config.env')
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} does not exist: copy tools/aws/config.env.example there and fill it in')
    cfg = {}
    for line in open(path, encoding='utf-8'):
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            k, v = line.split('=', 1)
            cfg[k.strip()] = v.strip().strip('"').strip("'")
    return cfg


def need(cfg, *keys):
    miss = [k for k in keys if not cfg.get(k)]
    if miss:
        raise KeyError(f'config.env lacks {miss}')
    return [cfg[k] for k in keys]


class Aws:
    """Thin wrapper over the AWS CLI. `runner(cmd_list) -> (returncode, stdout, stderr)` is injectable for tests."""

    def __init__(self, cfg, runner=None, allow_write=False, log=print):
        self.cfg, self.allow_write, self.log = cfg, allow_write, log
        self.runner = runner or self._subprocess

    @staticmethod
    def _subprocess(cmd):
        env = dict(os.environ, MSYS_NO_PATHCONV='1')
        p = subprocess.run(cmd, capture_output=True, text=True, env=env)
        return p.returncode, p.stdout, p.stderr

    def base(self):
        c = self.cfg
        return [c.get('AWS_BIN', 'aws'), '--profile', c['AWS_PROFILE'], '--region', c['AWS_REGION']]

    def run(self, *args, parse=True, check=True):
        verb = args[1] if len(args) > 1 else args[0]
        if not (verb.startswith(READ_PREFIXES) or '--dry-run' in args) and not self.allow_write:
            raise WriteNotAllowed(f'aws {" ".join(args[:2])}: a write call without --go')
        rc, out, err = self.runner(self.base() + list(args))
        if rc != 0 and check:
            raise RuntimeError(f'aws {" ".join(args[:2])} failed ({rc}): {err.strip()[:400]}')
        if not parse:
            return rc, out, err
        try:
            return json.loads(out) if out.strip() else None
        except ValueError:
            return out


def tag_spec(resource_type, extra=None):
    tags = [{'Key': TAG_KEY, 'Value': TAG_VALUE}] + [{'Key': k, 'Value': v} for k, v in (extra or {}).items()]
    return {'ResourceType': resource_type, 'Tags': tags}


def spot_price(aws, instance_type, days=3, zone=None):
    """(cheapest zone, median price there in the last `days` days) from the spot price history."""
    start = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days)).strftime('%Y-%m-%dT%H:%M:%SZ')
    hist = aws.run('ec2', 'describe-spot-price-history', '--instance-types', instance_type, '--product-descriptions',
                   'Linux/UNIX', '--start-time', start, '--output', 'json')
    by = {}
    for r in hist['SpotPriceHistory']:
        by.setdefault(r['AvailabilityZone'], []).append(float(r['SpotPrice']))
    if not by:
        raise RuntimeError(f'no spot price history for {instance_type}')
    med = {z: statistics.median(v) for z, v in by.items()}
    if zone == 'any':   # AWS places the instance: budget with the dearest zone
        z = max(med, key=med.get)
        return 'any', med[z]
    if zone and zone not in med:
        raise RuntimeError(f'no spot price history for {instance_type} in {zone}')
    zone = zone or min(med, key=med.get)
    return zone, med[zone]


def estimate(price_per_h, hours, volume_gb=100):
    """Estimated USD of one run: instance hours + public IPv4 + the EBS volume for those hours, x the margin. Data in is free;
    the result upload (a few GB) stays inside the 100 GB/month free egress allowance, so it adds nothing."""
    ebs = volume_gb * EBS_GB_MONTH_USD * (hours / (24 * 30))
    return round((price_per_h * hours + IPV4_USD_H * hours + ebs) * DATA_OVERHEAD, 2)


def cap_usd(cfg):
    credit = float(cfg.get('CREDIT_USD') or 0)
    return round(credit * float(cfg.get('CAP_FRACTION', 0.8)), 2)


COST_COLS = ['date', 'notebook', 'instance_type', 'hours', 'spot_price', 'estimated_usd', 'actual_usd']


def cost_log_path(cfg=None):
    return os.path.join(PRIVATE, 'cost_log.csv')


def append_cost(row, path=None):
    path = path or cost_log_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=COST_COLS)
        if new:
            w.writeheader()
        w.writerow({c: row.get(c, '') for c in COST_COLS})


def read_cost(path=None):
    path = path or cost_log_path()
    if not os.path.exists(path):
        return []
    return list(csv.DictReader(open(path, encoding='utf-8')))


def spent_estimate(rows):
    return round(sum(float(r['actual_usd'] or r['estimated_usd'] or 0) for r in rows), 2)
