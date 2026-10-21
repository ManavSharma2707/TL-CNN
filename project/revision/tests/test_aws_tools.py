import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools', 'aws'))
import awsctl  # noqa: E402
import common as C  # noqa: E402

CFG = {'AWS_PROFILE': 'p', 'AWS_REGION': 'us-east-1', 'BUCKET': 'b', 'ROLE_NAME': 'r', 'PROFILE_NAME': 'ip',
       'SG_NAME': 's', 'LT_NAME': 'l', 'CREDIT_USD': '100', 'CAP_FRACTION': '0.8'}


def fake(calls, responses=None):
    def run(cmd):
        calls.append(cmd)
        for key, out in (responses or {}).items():
            if key in cmd:
                return 0, json.dumps(out), ''
        return 0, '{}', ''
    return run


class Args:
    def __init__(self, go):
        self.go = go


class AwsTools(unittest.TestCase):
    def test_write_blocked_without_go(self):
        aws = C.Aws(CFG, runner=fake([]), allow_write=False)
        with self.assertRaises(C.WriteNotAllowed):
            aws.run('ec2', 'terminate-instances', '--instance-ids', 'x')
        aws.run('ec2', 'describe-instances')
        aws.run('ec2', 'run-instances', '--dry-run')

    def test_estimate_and_cap(self):
        self.assertEqual(C.cap_usd(CFG), 80.0)
        self.assertGreater(C.estimate(0.3, 10), 3.0)

    def test_spot_price_picks_cheapest_zone(self):
        hist = {'SpotPriceHistory': [{'AvailabilityZone': 'a', 'SpotPrice': '0.30'},
                                     {'AvailabilityZone': 'b', 'SpotPrice': '0.20'}]}
        aws = C.Aws(CFG, runner=fake([], {'describe-spot-price-history': hist}))
        self.assertEqual(C.spot_price(aws, 'g4dn.xlarge'), ('b', 0.2))

    def test_setup_dry_run_makes_no_calls(self):
        calls = []
        awsctl.cmd_setup(awsctl.make_aws(CFG, False, fake(calls)), CFG, Args(False))
        self.assertEqual(calls, [])

    def test_teardown_dry_run_only_reads(self):
        calls = []
        resp = {'describe-instances': {'Reservations': [{'Instances': [{'InstanceId': 'i-1'}]}]},
                'describe-volumes': {'Volumes': []}, 'describe-spot-instance-requests': {'SpotInstanceRequests': []}}
        awsctl.cmd_teardown(awsctl.make_aws(CFG, False, fake(calls, resp)), CFG, Args(False))
        self.assertTrue(calls and all(c[6].startswith('describe') for c in calls), calls)

    def test_userdata_rendering_fills_every_marker(self):
        job = {'kaggle_user': 'u', 'kernel': 'u/k', 'resume_kernel': 'u/k', 'datasets': ['a/b', 'c/d'], 'out_slug': 'o'}
        ud = awsctl.render_userdata(job, CFG, 'TOKEN', 'g4dn.xlarge', 240)
        self.assertNotRegex(ud, r'__[A-Z_]+__')
        self.assertIn("KAGGLE_API_TOKEN='TOKEN'", ud)
        self.assertIn('for d in a/b c/d; do', ud)
        self.assertLess(len(ud.encode()), 16000)

    def test_cost_log_roundtrip(self):
        p = os.path.join(tempfile.mkdtemp(), 'c.csv')
        C.append_cost({'notebook': 'R00', 'estimated_usd': '1.5'}, p)
        C.append_cost({'notebook': 'R01', 'estimated_usd': '2', 'actual_usd': '1'}, p)
        self.assertEqual(C.spent_estimate(C.read_cost(p)), 2.5)


if __name__ == '__main__':
    unittest.main()
