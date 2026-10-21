"""AWS control for the revision runs: `python tools/aws/awsctl.py <command> [--go]`.

Commands: estimate | setup | launch | log | status | teardown | cost.
Everything that creates, changes or deletes a resource needs `--go`; without it the command prints what it would do and
the estimated cost, and calls only read-only AWS verbs (CLAUDE.md section 7). All settings come from
_private/aws/config.env; resources are tagged Project=tlcnn-revision so teardown can find them."""
import argparse
import datetime
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def make_aws(cfg, go, runner=None):
    return C.Aws(cfg, runner=runner, allow_write=go)


def cmd_estimate(aws, cfg, args):
    itype = args.instance_type
    zone, price = C.spot_price(aws, itype)
    est = C.estimate(price, args.hours, int(cfg.get('VOLUME_GB', 100)))
    print(f'{itype}: cheapest zone {zone}, median spot {price:.4f} USD/h')
    print(f'{args.hours:g} h on it: about {est} USD (incl. EBS and 20 % overhead); cap {C.cap_usd(cfg)} USD')
    print(f'spent so far (cost_log): {C.spent_estimate(C.read_cost())} USD')
    return est


def _exists(aws, *args):
    try:
        return aws.run(*args)
    except RuntimeError:
        return None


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


def cmd_setup(aws, cfg, args):
    """Only a security group without inbound rules: no bucket, no IAM role (Kaggle datasets carry the data)."""
    print('setup would create (if missing): security group', cfg.get('SG_NAME'), 'without inbound rules')
    if not args.go:
        print('dry run: pass --go')
        return
    print('security group', ensure_sg(aws, cfg, True))


def load_jobs():
    import json
    return json.load(open(os.path.join(C.PRIVATE, 'jobs.json'), encoding='utf-8'))


def render_userdata(job, cfg, token, itype, watchdog_min):
    tpl = open(os.path.join(C.HERE, 'instance', 'job.sh.tpl'), encoding='utf-8').read()
    vals = {'KAGGLE_TOKEN': token, 'KAGGLE_USER': job['kaggle_user'], 'INSTANCE_TYPE': itype,
            'WATCHDOG_MIN': str(watchdog_min), 'DATASETS': ' '.join(job['datasets']), 'RESUME_KERNEL': job.get('resume_kernel', ''),
            'KERNEL': job['kernel'], 'OUT_SLUG': job['out_slug'], 'OUT_TITLE': job['out_slug']}
    for k, v in vals.items():
        tpl = tpl.replace(f'__{k}__', v)
    return tpl


def cmd_launch(aws, cfg, args):
    """Show the exact configuration + cost; with --go run one spot instance that executes the job in jobs.json."""
    import tempfile
    job = load_jobs()[args.job]
    itype = args.instance_type
    zone, price = C.spot_price(aws, itype)
    ami = aws.run('ssm', 'get-parameter', '--name', cfg['AMI_SSM_PARAM'])['Parameter']['Value']
    subnet = aws.run('ec2', 'describe-subnets', '--filters', 'Name=default-for-az,Values=true', f'Name=availability-zone,Values={zone}')['Subnets'][0]['SubnetId']
    sg = ensure_sg(aws, cfg, args.go)
    vol = int(cfg.get('VOLUME_GB', 100))
    est = C.estimate(price, args.hours, vol)
    print(f'job {args.job}: {itype} SPOT one-time (terminate on interruption), zone {zone}, ~{price:.4f} USD/h')
    print(f'AMI {ami}; root volume {vol} GB gp3 (delete on termination); security group {sg or "tlcnn-no-inbound (to be created)"}; '
          f'no IAM role; watchdog {int(args.hours * 60)} min')
    print(f'estimated cost for {args.hours:g} h: {est} USD; cap {C.cap_usd(cfg)} USD; spent {C.spent_estimate(C.read_cost())} USD')
    if not args.go:
        print('dry run: pass --go to launch')
        return
    token = open(os.path.join(C.REPO, '_private', 'creds', job['kaggle_label'], 'access_token'), encoding='utf-8').read().strip()
    ud = render_userdata(job, cfg, token, itype, int(args.hours * 60))
    with tempfile.NamedTemporaryFile('w', suffix='.sh', delete=False, newline=chr(10)) as f:
        f.write(ud)
    try:
        r = aws.run('ec2', 'run-instances', '--image-id', ami, '--instance-type', itype, '--subnet-id', subnet,
                    '--security-group-ids', sg, '--instance-market-options',
                    'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}',
                    '--instance-initiated-shutdown-behavior', 'terminate', '--block-device-mappings',
                    f'DeviceName=/dev/sda1,Ebs={{VolumeSize={vol},VolumeType=gp3,DeleteOnTermination=true}}',
                    '--tag-specifications', 'ResourceType=instance,Tags=[{Key=%s,Value=%s},{Key=Name,Value=tlcnn-%s}]' % (C.TAG_KEY, C.TAG_VALUE, args.job),
                    'ResourceType=volume,Tags=[{Key=%s,Value=%s}]' % (C.TAG_KEY, C.TAG_VALUE),
                    '--user-data', 'fileb://' + f.name.replace(os.sep, '/'))
    finally:
        os.unlink(f.name)
    iid = r['Instances'][0]['InstanceId']
    C.append_cost({'date': datetime.date.today().isoformat(), 'notebook': args.job, 'instance_type': itype, 'hours': args.hours,
                   'spot_price': price, 'estimated_usd': est})
    print('launched', iid)


def cmd_log(aws, cfg, args):
    """Last lines of the serial console of the newest tagged instance (read-only)."""
    ids = instance_ids(aws)
    if not ids:
        print('no live tagged instance')
        return
    out = aws.run('ec2', 'get-console-output', '--instance-id', ids[0], '--latest', '--output', 'text')
    print(chr(10).join(str(out).splitlines()[-args.lines:]))


def instance_ids(aws):
    r = aws.run('ec2', 'describe-instances', '--filters', f'Name=tag:{C.TAG_KEY},Values={C.TAG_VALUE}',
                'Name=instance-state-name,Values=pending,running,stopping,stopped')
    return [i['InstanceId'] for res in r['Reservations'] for i in res['Instances']]


def cmd_status(aws, cfg, args):
    ids = instance_ids(aws)
    print(f'{len(ids)} tagged instance(s) alive' + (': ' + ' '.join(ids) if ids else ''))
    return ids


def cmd_teardown(aws, cfg, args):
    """Terminate tagged instances, cancel spot requests, delete free tagged volumes. Bucket/role/SG stay."""
    ids = instance_ids(aws)
    vols = aws.run('ec2', 'describe-volumes', '--filters', f'Name=tag:{C.TAG_KEY},Values={C.TAG_VALUE}',
                   'Name=status,Values=available')['Volumes']
    reqs = aws.run('ec2', 'describe-spot-instance-requests', '--filters', 'Name=state,Values=open,active')['SpotInstanceRequests']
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
    print(f'{len(rows)} logged run(s), about {C.spent_estimate(rows)} USD of cap {C.cap_usd(cfg)} USD')


COMMANDS = {'launch': cmd_launch, 'log': cmd_log, 'estimate': cmd_estimate, 'setup': cmd_setup, 'status': cmd_status, 'teardown': cmd_teardown, 'cost': cmd_cost}


def main(argv=None, runner=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('command', choices=sorted(COMMANDS))
    ap.add_argument('--go', action='store_true', help='allow billable / resource-changing calls')
    ap.add_argument('--instance-type', default='g4dn.xlarge')
    ap.add_argument('--hours', type=float, default=1.0)
    ap.add_argument('--job', default='R06b')
    ap.add_argument('--lines', type=int, default=25)
    ap.add_argument('--config')
    args = ap.parse_args(argv)
    cfg = C.load_config(args.config)
    return COMMANDS[args.command](make_aws(cfg, args.go, runner), cfg, args)


if __name__ == '__main__':
    main()
