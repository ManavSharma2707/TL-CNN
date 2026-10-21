"""AWS control for the revision runs: `python tools/aws/awsctl.py <command> [--go]`.

Commands: estimate | setup | status | teardown | cost.
Everything that creates, changes or deletes a resource needs `--go`; without it the command prints what it would do and
the estimated cost, and calls only read-only AWS verbs (CLAUDE.md section 7). All settings come from
_private/aws/config.env; resources are tagged Project=tlcnn-revision so teardown can find them."""
import argparse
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


def cmd_setup(aws, cfg, args):
    """Bucket, instance role+profile, security group (no inbound). Idempotent; launch template comes with launch."""
    bucket, role, prof, sg = C.need(cfg, 'BUCKET', 'ROLE_NAME', 'PROFILE_NAME', 'SG_NAME')
    print('setup would create (if missing): private encrypted bucket; IAM role + instance profile limited to the bucket; '
          'security group without inbound rules')
    if not args.go:
        print('dry run: pass --go after the cost is accepted')
        return
    region = cfg['AWS_REGION']
    if _exists(aws, 's3api', 'head-bucket', '--bucket', bucket) is None:
        a = ['s3api', 'create-bucket', '--bucket', bucket]
        if region != 'us-east-1':
            a += ['--create-bucket-configuration', f'LocationConstraint={region}']
        aws.run(*a)
        aws.run('s3api', 'put-public-access-block', '--bucket', bucket, '--public-access-block-configuration',
                'BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true')
        aws.run('s3api', 'put-bucket-encryption', '--bucket', bucket, '--server-side-encryption-configuration',
                '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"AES256"}}]}')
    if _exists(aws, 'iam', 'get-role', '--role-name', role) is None:
        trust = ('{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},'
                 '"Action":"sts:AssumeRole"}]}')
        aws.run('iam', 'create-role', '--role-name', role, '--assume-role-policy-document', trust,
                '--tags', f'Key={C.TAG_KEY},Value={C.TAG_VALUE}')
        pol = ('{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Action":["s3:GetObject","s3:PutObject",'
               '"s3:ListBucket"],"Resource":["arn:aws:s3:::%s","arn:aws:s3:::%s/*"]}]}' % (bucket, bucket))
        aws.run('iam', 'put-role-policy', '--role-name', role, '--policy-name', 'bucket-only', '--policy-document', pol)
    if _exists(aws, 'iam', 'get-instance-profile', '--instance-profile-name', prof) is None:
        aws.run('iam', 'create-instance-profile', '--instance-profile-name', prof)
        aws.run('iam', 'add-role-to-instance-profile', '--instance-profile-name', prof, '--role-name', role)
    sgs = _exists(aws, 'ec2', 'describe-security-groups', '--filters', f'Name=group-name,Values={sg}')
    if not (sgs or {}).get('SecurityGroups'):
        aws.run('ec2', 'create-security-group', '--group-name', sg, '--description', 'no inbound',
                '--tag-specifications', f'ResourceType=security-group,Tags=[{{Key={C.TAG_KEY},Value={C.TAG_VALUE}}}]')
    print('setup done')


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


COMMANDS = {'estimate': cmd_estimate, 'setup': cmd_setup, 'status': cmd_status, 'teardown': cmd_teardown, 'cost': cmd_cost}


def main(argv=None, runner=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('command', choices=sorted(COMMANDS))
    ap.add_argument('--go', action='store_true', help='allow billable / resource-changing calls')
    ap.add_argument('--instance-type', default='g4dn.xlarge')
    ap.add_argument('--hours', type=float, default=1.0)
    ap.add_argument('--config')
    args = ap.parse_args(argv)
    cfg = C.load_config(args.config)
    return COMMANDS[args.command](make_aws(cfg, args.go, runner), cfg, args)


if __name__ == '__main__':
    main()
