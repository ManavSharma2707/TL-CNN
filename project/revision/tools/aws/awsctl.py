"""AWS control for the revision runs: `python tools/aws/awsctl.py <command> [--job R06b] [--go]`.

Commands: estimate | setup | launch | log | finish | status | teardown | cost.
Everything that creates, changes or deletes a resource needs `--go`; without it the command prints what it would do and
the estimated cost, and calls only read-only AWS verbs (CLAUDE.md section 7). All settings come from the git-ignored
_private/aws/config.env and _private/aws/jobs.json; resources carry the tags Project=tlcnn-revision and Job=<name>, so
`finish` only ever touches the resources of its own job. The Kaggle token lives in an SSM SecureString parameter that the
instance role may read; it is never in the user data, a command line, a log or a tracked file."""
import argparse
import datetime
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

MAX_ESTIMATE_USD = 2.0
G_VT_SPOT_QUOTA = 'L-3819A6DF'


def make_aws(cfg, go, runner=None):
    return C.Aws(cfg, runner=runner, allow_write=go)


def cmd_estimate(aws, cfg, args):
    itype = args.instance_type
    zone, price = C.spot_price(aws, itype)
    est = C.estimate(price, args.hours, int(cfg.get('VOLUME_GB', 100)))
    print(f'{itype}: cheapest zone {zone}, median spot {price:.4f} USD/h')
    print(f'{args.hours:g} h on it: about {est} USD (incl. IPv4, EBS and 20 % margin); cap {C.cap_usd(cfg)} USD (guardrail only)')
    print(f'spent so far (cost_log): {C.spent_estimate(C.read_cost())} USD')
    return est


def _exists(aws, *args):
    try:
        return aws.run(*args)
    except RuntimeError:
        return None


def load_jobs():
    return json.load(open(os.path.join(C.PRIVATE, 'jobs.json'), encoding='utf-8'))


def ensure_sg(aws, cfg, go):
    """Security group without inbound rules (outbound only). Returns its id, or None in a dry run when missing."""
    sg = C.need(cfg, 'SG_NAME')[0]
    r = aws.run('ec2', 'describe-security-groups', '--filters', f'Name=group-name,Values={sg}')
    if r['SecurityGroups']:
        return r['SecurityGroups'][0]['GroupId']
    if not go:
        return None
    return aws.run('ec2', 'create-security-group', '--group-name', sg, '--description', 'no inbound', '--tag-specifications',
                   f'ResourceType=security-group,Tags=[{{Key={C.TAG_KEY},Value={C.TAG_VALUE}}}]')['GroupId']


def token_param(job_name, job):
    return job.get('token_param') or f'/tlcnn/{job_name.lower()}/kaggle-token'


def names(job_name):
    j = job_name.lower()
    return f'tlcnn-{j}-role', f'tlcnn-{j}-profile'


def account_id(aws):
    return aws.run('sts', 'get-caller-identity')['Account']


def policy_doc(aws, cfg, param):
    """Instance role policy: read exactly one parameter (the default aws/ssm key needs no extra KMS statement)."""
    arn = f'arn:aws:ssm:{cfg["AWS_REGION"]}:{account_id(aws)}:parameter{param}'
    return json.dumps({'Version': '2012-10-17', 'Statement': [{'Effect': 'Allow', 'Action': 'ssm:GetParameter', 'Resource': arn}]})


def ensure_role(aws, cfg, job_name, param, go):
    role, prof = names(job_name)
    have_role = _exists(aws, 'iam', 'get-role', '--role-name', role)
    have_prof = _exists(aws, 'iam', 'get-instance-profile', '--instance-profile-name', prof)
    if not go:
        return bool(have_role and have_prof)
    if not have_role:
        trust = json.dumps({'Version': '2012-10-17', 'Statement': [{'Effect': 'Allow', 'Principal': {'Service': 'ec2.amazonaws.com'},
                                                                   'Action': 'sts:AssumeRole'}]})
        aws.run('iam', 'create-role', '--role-name', role, '--assume-role-policy-document', trust,
                '--tags', f'Key={C.TAG_KEY},Value={C.TAG_VALUE}')
    aws.run('iam', 'put-role-policy', '--role-name', role, '--policy-name', 'read-token', '--policy-document', policy_doc(aws, cfg, param))
    if not have_prof:
        aws.run('iam', 'create-instance-profile', '--instance-profile-name', prof)
        aws.run('iam', 'add-role-to-instance-profile', '--instance-profile-name', prof, '--role-name', role)
    return True


def put_token(aws, job, param):
    """SecureString parameter; the value goes through a temp file (never a command-line argument or a log line)."""
    import tempfile
    token = open(os.path.join(C.REPO, '_private', 'creds', job['kaggle_label'], 'access_token'), encoding='utf-8').read().strip()
    with tempfile.NamedTemporaryFile('w', delete=False) as f:
        f.write(token)
    try:
        aws.run('ssm', 'put-parameter', '--name', param, '--type', 'SecureString', '--overwrite',
                '--value', 'file://' + f.name.replace(os.sep, '/'))
    finally:
        os.unlink(f.name)


def cmd_setup(aws, cfg, args):
    """Security group without inbound rules + the run's instance role/profile (may read one SSM parameter only)."""
    job = load_jobs()[args.job]
    param = token_param(args.job, job)
    role, prof = names(args.job)
    print(f'setup would create (if missing): security group {cfg.get("SG_NAME")} without inbound rules; role {role} / profile {prof} '
          f'allowed ssm:GetParameter on {param} only')
    if not args.go:
        print('dry run: pass --go')
        return
    print('security group', ensure_sg(aws, cfg, True))
    ensure_role(aws, cfg, args.job, param, True)
    print('role + profile ready')


def render_userdata(job, cfg, itype, watchdog_min, param):
    """The user data names the parameter, never the token."""
    tpl = open(os.path.join(C.HERE, 'instance', 'job.sh.tpl'), encoding='utf-8').read()
    vals = {'TOKEN_PARAM': param, 'KAGGLE_USER': job['kaggle_user'], 'INSTANCE_TYPE': itype, 'REGION': cfg['AWS_REGION'],
            'WATCHDOG_MIN': str(watchdog_min), 'DATASETS': ' '.join(job['datasets']), 'RESUME_KERNEL': job.get('resume_kernel', ''),
            'KERNEL': job['kernel'], 'OUT_SLUG': job['out_slug']}
    for k, v in vals.items():
        tpl = tpl.replace(f'__{k}__', v)
    return tpl


def live_resources(aws, job_name):
    """Instances / spot requests / volumes of this job (tag Job=<name>), live states only."""
    flt = [f'Name=tag:{C.TAG_KEY},Values={C.TAG_VALUE}', f'Name=tag:Job,Values={job_name}']
    inst = aws.run('ec2', 'describe-instances', '--filters', *flt,
                   'Name=instance-state-name,Values=pending,running,stopping,stopped,shutting-down')
    ids = [i['InstanceId'] for r in inst['Reservations'] for i in r['Instances']]
    vols = aws.run('ec2', 'describe-volumes', '--filters', *flt)['Volumes']
    reqs = []
    if ids:
        reqs = [r for r in aws.run('ec2', 'describe-spot-instance-requests')['SpotInstanceRequests']
                if r['State'] in ('open', 'active') and r.get('InstanceId') in ids]
    return ids, vols, reqs


def cmd_launch(aws, cfg, args):
    """Mandatory checks, then (--go) one spot instance that runs the job in jobs.json. Prints the exact configuration first."""
    import tempfile
    job = load_jobs()[args.job]
    param = token_param(args.job, job)
    itype = args.instance_type
    problems = []
    who = aws.run('sts', 'get-caller-identity')['Arn']
    if not who.endswith('user/tlcnn-cli'):
        problems.append('active identity is not user/tlcnn-cli')
    zone, price = C.spot_price(aws, itype, zone=args.zone)
    ami = aws.run('ssm', 'get-parameter', '--name', cfg['AMI_SSM_PARAM'])['Parameter']['Value']
    if cfg.get('AMI_ID') and cfg['AMI_ID'] != ami:
        problems.append(f'AMI changed: pinned {cfg["AMI_ID"]}, latest {ami}')
    ids, vols, reqs = live_resources(aws, args.job)
    if ids or reqs or vols:
        problems.append(f'earlier attempt not cleaned: {len(ids)} instance(s), {len(reqs)} spot request(s), {len(vols)} volume(s); run finish')
    try:
        q = aws.run('service-quotas', 'get-service-quota', '--service-code', 'ec2', '--quota-code', G_VT_SPOT_QUOTA)['Quota']['Value']
        if q < C.INSTANCE_VCPU[itype]:
            problems.append(f'spot G/VT quota {q:g} vCPU < {C.INSTANCE_VCPU[itype]}')
        quota_txt = f'{q:g} vCPU'
    except RuntimeError as e:
        quota_txt = 'unreadable (%s)' % str(e)[:80]
    vol = int(cfg.get('VOLUME_GB', 100))
    est = C.estimate(price, args.hours, vol)
    if est > MAX_ESTIMATE_USD:
        problems.append(f'estimate {est} USD above the {MAX_ESTIMATE_USD} USD limit')
    role, prof = names(args.job)
    if not ensure_role(aws, cfg, args.job, param, False):
        problems.append(f'role/profile {role}/{prof} missing: run setup --go')
    subnet_args = []
    if zone != 'any':
        subnet_args = ['--subnet-id', aws.run('ec2', 'describe-subnets', '--filters', 'Name=default-for-az,Values=true',
                                              f'Name=availability-zone,Values={zone}')['Subnets'][0]['SubnetId']]
    sg = ensure_sg(aws, cfg, False)
    if not sg:
        problems.append('security group missing: run setup --go')
    print(f'job {args.job} as {who.split(":")[-1]}: {itype} SPOT one-time (terminate on interruption), zone {zone}, '
          f'~{price:.4f} USD/h; spot G/VT quota {quota_txt}')
    print(f'AMI {ami}; root {vol} GB gp3 (delete on termination); security group {sg}; role/profile {role}/{prof}; '
          f'token parameter {param}; watchdog {int(args.hours * 60)} min (instance terminates)')
    print(f'estimated cost {args.hours:g} h: {est} USD (compute + IPv4 + volume + 20 % margin; data in free, upload inside the free '
          f'egress); application guardrail {C.cap_usd(cfg)} USD (NOT an AWS-enforced limit); spent {C.spent_estimate(C.read_cost())} USD')
    if problems:
        print('BLOCKED:')
        for p in problems:
            print('  -', p)
        return 1
    if not args.go:
        print('dry run: all checks passed; pass --go to launch')
        return 0
    put_token(aws, job, param)
    ud = render_userdata(job, cfg, itype, int(args.hours * 60), param)
    with tempfile.NamedTemporaryFile('w', suffix='.sh', delete=False, newline=chr(10)) as f:
        f.write(ud)
    tags = f'{{Key={C.TAG_KEY},Value={C.TAG_VALUE}}},{{Key=Job,Value={args.job}}}'
    try:
        r = aws.run('ec2', 'run-instances', '--image-id', ami, '--instance-type', itype, *subnet_args,
                    '--security-group-ids', sg, '--iam-instance-profile', f'Name={prof}', '--instance-market-options',
                    'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}',
                    '--instance-initiated-shutdown-behavior', 'terminate', '--block-device-mappings',
                    f'DeviceName=/dev/sda1,Ebs={{VolumeSize={vol},VolumeType=gp3,DeleteOnTermination=true}}',
                    '--metadata-options', 'HttpTokens=required,HttpPutResponseHopLimit=1',
                    '--tag-specifications', f'ResourceType=instance,Tags=[{tags},{{Key=Name,Value=tlcnn-{args.job}}}]',
                    f'ResourceType=volume,Tags=[{tags}]', '--user-data', 'fileb://' + f.name.replace(os.sep, '/'))
    finally:
        os.unlink(f.name)
    inst = r['Instances'][0]
    now = datetime.datetime.now(datetime.timezone.utc)
    C.append_cost({'date': now.date().isoformat(), 'notebook': args.job, 'instance_type': itype, 'hours': args.hours,
                   'spot_price': price, 'estimated_usd': est})
    print(f'launched {inst["InstanceId"]} spot request {inst.get("SpotInstanceRequestId", "?")} zone {zone} '
          f'state {inst["State"]["Name"]} (placed in {inst.get("Placement", {}).get("AvailabilityZone", "?")}) start {now:%H:%M}Z deadline {(now + datetime.timedelta(hours=args.hours)):%H:%M}Z')
    print(f'follow: python tools/aws/awsctl.py log --job {args.job}   after the run: python tools/aws/awsctl.py finish --job {args.job} --go')
    return 0


def kaggle_published(job):
    """True when the output dataset of the run exists on Kaggle (private; read with the run's own token)."""
    sys.path.insert(0, os.path.join(C.REPO, '_private', 'tools'))
    from kg import kg
    rc, out = kg(job['kaggle_label'], 'datasets', 'status', f'{job["kaggle_user"]}/{job["out_slug"]}')
    return rc == 0 and 'ready' in out.lower()


def cmd_finish(aws, cfg, args, published=None):
    """Idempotent end-of-run check for one job: success, timeout, launch failure and spot interruption all end here.
    Only resources with the tag Job=<name> are touched. With --go it removes leftovers; the SSM token parameter is deleted
    only when the result is published (or with --abandon). An unpublished result keeps the parameter for a retry."""
    job = load_jobs()[args.job]
    param = token_param(args.job, job)
    ids, vols, reqs = live_resources(aws, args.job)
    free = [v for v in vols if v['State'] == 'available']
    pub = published if published is not None else kaggle_published(job)
    print(f'{args.job}: instances alive {len(ids)}, spot requests {len(reqs)}, volumes {len(vols)}, result published: {pub}')
    if ids:
        print('  - instance still alive:', ' '.join(ids), '(running or shutting down; rerun finish later, --go --abandon terminates it)')
    if not args.go:
        print('dry run: pass --go to clean up')
        return 0 if not (ids or reqs or vols) and pub else 1
    if ids and args.abandon:
        aws.run('ec2', 'terminate-instances', '--instance-ids', *ids)
    if reqs and (args.abandon or not ids):
        aws.run('ec2', 'cancel-spot-instance-requests', '--spot-instance-request-ids', *[r['SpotInstanceRequestId'] for r in reqs])
    for v in free:
        aws.run('ec2', 'delete-volume', '--volume-id', v['VolumeId'])
    ids, vols, reqs = live_resources(aws, args.job)
    left = bool(ids or reqs or vols)
    if left:
        print('LEFT OVER (rerun finish --go when the instance is gone; volumes of a terminating instance disappear with it):',
              ids, [r['SpotInstanceRequestId'] for r in reqs], [v['VolumeId'] for v in vols])
    if pub and not left:
        _exists(aws, 'ssm', 'delete-parameter', '--name', param)
        print('token parameter deleted; no billable resource of this job remains')
        return 0
    if not pub:
        print('result NOT published: token parameter kept for a retry (a relaunch resumes from the Kaggle output); '
              'finish --go --abandon gives up and deletes it')
        if args.abandon and not left:
            _exists(aws, 'ssm', 'delete-parameter', '--name', param)
            print('abandoned: token parameter deleted')
    return 1


def instance_ids(aws, job=None):
    flt = [f'Name=tag:{C.TAG_KEY},Values={C.TAG_VALUE}']
    if job:
        flt.append(f'Name=tag:Job,Values={job}')
    r = aws.run('ec2', 'describe-instances', '--filters', *flt, 'Name=instance-state-name,Values=pending,running,stopping,stopped')
    return [i['InstanceId'] for res in r['Reservations'] for i in res['Instances']]


def cmd_log(aws, cfg, args):
    """Last lines of the serial console of the job's instance (read-only)."""
    ids = instance_ids(aws, args.job)
    if not ids:
        print('no live instance for', args.job)
        return
    out = aws.run('ec2', 'get-console-output', '--instance-id', ids[0], '--latest', '--output', 'text')
    print(chr(10).join(str(out).splitlines()[-args.lines:]))


def cmd_status(aws, cfg, args):
    ids = instance_ids(aws)
    print(f'{len(ids)} tagged instance(s) alive' + (': ' + ' '.join(ids) if ids else ''))
    return ids


def cmd_teardown(aws, cfg, args):
    """Emergency cleanup of EVERYTHING tagged Project=tlcnn-revision (all jobs): instances, spot requests, free volumes."""
    ids = instance_ids(aws)
    vols = aws.run('ec2', 'describe-volumes', '--filters', f'Name=tag:{C.TAG_KEY},Values={C.TAG_VALUE}',
                   'Name=status,Values=available')['Volumes']
    reqs = [r for r in aws.run('ec2', 'describe-spot-instance-requests')['SpotInstanceRequests']
            if r['State'] in ('open', 'active') and r.get('InstanceId') in ids]
    print(f'teardown: {len(ids)} instance(s), {len(vols)} free volume(s), {len(reqs)} spot request(s)')
    if not args.go:
        print('dry run: pass --go')
        return
    if reqs:
        aws.run('ec2', 'cancel-spot-instance-requests', '--spot-instance-request-ids',
                *[r['SpotInstanceRequestId'] for r in reqs])
    if ids:
        aws.run('ec2', 'terminate-instances', '--instance-ids', *ids)
    for v in vols:
        aws.run('ec2', 'delete-volume', '--volume-id', v['VolumeId'])
    left = instance_ids(aws)
    print('teardown check:', 'clean' if not left else f'still alive: {left}')


def cmd_cost(aws, cfg, args):
    rows = C.read_cost()
    print(f'{len(rows)} logged run(s), about {C.spent_estimate(rows)} USD of guardrail {C.cap_usd(cfg)} USD')


COMMANDS = {'launch': cmd_launch, 'finish': cmd_finish, 'log': cmd_log, 'estimate': cmd_estimate, 'setup': cmd_setup,
            'status': cmd_status, 'teardown': cmd_teardown, 'cost': cmd_cost}


def main(argv=None, runner=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('command', choices=sorted(COMMANDS))
    ap.add_argument('--go', action='store_true', help='allow billable / resource-changing calls')
    ap.add_argument('--instance-type', default='g4dn.xlarge')
    ap.add_argument('--hours', type=float, default=1.0)
    ap.add_argument('--job', default='R06b')
    ap.add_argument('--zone', help='launch: force this availability zone instead of the cheapest')
    ap.add_argument('--abandon', action='store_true', help='finish: terminate a live instance / give up on an unpublished result')
    ap.add_argument('--lines', type=int, default=25)
    ap.add_argument('--config')
    args = ap.parse_args(argv)
    cfg = C.load_config(args.config)
    return COMMANDS[args.command](make_aws(cfg, args.go, runner), cfg, args)


if __name__ == '__main__':
    sys.exit(main() or 0)
