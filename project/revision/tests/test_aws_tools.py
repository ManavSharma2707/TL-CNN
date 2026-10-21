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
        self.go, self.job, self.abandon, self.zone = go, 'R06b', False, None


awsctl.load_jobs = lambda: {'R06b': {'kaggle_label': 'x', 'kaggle_user': 'u', 'out_slug': 'outslug', 'datasets': [], 'kernel': 'u/k'}}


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

    def test_spot_price_zone_override(self):
        hist = {'SpotPriceHistory': [{'AvailabilityZone': 'a', 'SpotPrice': '0.30'}, {'AvailabilityZone': 'b', 'SpotPrice': '0.20'}]}
        aws = C.Aws(CFG, runner=fake([], {'describe-spot-price-history': hist}))
        self.assertEqual(C.spot_price(aws, 'g4dn.xlarge', zone='a'), ('a', 0.3))
        with self.assertRaises(RuntimeError):
            C.spot_price(aws, 'g4dn.xlarge', zone='z')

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

    def test_userdata_names_the_parameter_never_the_token(self):
        job = {'kaggle_user': 'u', 'kernel': 'u/k', 'resume_kernel': 'u/k', 'datasets': ['a/b', 'c/d'], 'out_slug': 'outslug'}
        ud = awsctl.render_userdata(job, CFG, 'g4dn.xlarge', 240, '/tlcnn/r06b/kaggle-token')
        self.assertNotRegex(ud, r'__[A-Z_]+__')
        self.assertIn('/tlcnn/r06b/kaggle-token', ud)
        self.assertNotIn("KAGGLE_API_TOKEN='", ud)  # only the per-command form KAGGLE_API_TOKEN=\"$(tok)\" exists
        self.assertNotIn('set -x', ud)
        self.assertIn('for d in a/b c/d; do', ud)
        self.assertIn('shutdown -h +240', ud)
        self.assertLess(len(ud.encode()), 16000)

    def test_estimate_includes_ipv4_and_volume(self):
        base = 0.3052 * 4
        est = C.estimate(0.3052, 4, 100)
        self.assertGreater(est, base * 1.2)
        self.assertLess(est, 2.0)

    def test_put_token_uses_a_file_not_an_argument(self):
        calls = []
        d = tempfile.mkdtemp()
        os.makedirs(os.path.join(d, '_private', 'creds', 'x'))
        open(os.path.join(d, '_private', 'creds', 'x', 'access_token'), 'w').write('SECRET-TOKEN')
        old = C.REPO
        C.REPO = d
        try:
            awsctl.put_token(awsctl.make_aws(CFG, True, fake(calls)), {'kaggle_label': 'x'}, '/p')
        finally:
            C.REPO = old
        flat = ' '.join(' '.join(c) for c in calls)
        self.assertNotIn('SECRET-TOKEN', flat)
        self.assertIn('file://', flat)

    def _finish(self, ids, vols, reqs, published, go=True, abandon=False):
        calls = []
        resp = {'describe-instances': {'Reservations': [{'Instances': [{'InstanceId': i} for i in ids]}] if ids else []},
                'describe-volumes': {'Volumes': vols}, 'describe-spot-instance-requests': {'SpotInstanceRequests': reqs}}
        args = type('A', (), {'go': go, 'abandon': abandon, 'job': 'R06b'})()
        old = awsctl.load_jobs
        awsctl.load_jobs = lambda: {'R06b': {'kaggle_label': 'x', 'kaggle_user': 'u', 'out_slug': 'o'}}
        try:
            rc = awsctl.cmd_finish(awsctl.make_aws(CFG, go, fake(calls, resp)), CFG, args, published=published)
        finally:
            awsctl.load_jobs = old
        return rc, [' '.join(c) for c in calls]

    def test_finish_success_deletes_parameter(self):
        rc, calls = self._finish([], [], [], True)
        self.assertEqual(rc, 0)
        self.assertTrue(any('delete-parameter' in c for c in calls))

    def test_finish_unpublished_keeps_token_for_retry(self):
        rc, calls = self._finish([], [], [], False)
        self.assertEqual(rc, 1)
        self.assertFalse(any('delete-parameter' in c for c in calls))

    def test_finish_abandon_unpublished_deletes_parameter(self):
        rc, calls = self._finish([], [], [], False, abandon=True)
        self.assertTrue(any('delete-parameter' in c for c in calls))

    def test_finish_live_instance_is_not_deleted_without_abandon(self):
        rc, calls = self._finish(['i-1'], [], [], True)
        self.assertEqual(rc, 1)
        self.assertFalse(any('terminate-instances' in c or 'delete-parameter' in c for c in calls))

    def test_finish_abandon_terminates_live_instance(self):
        rc, calls = self._finish(['i-1'], [], [], False, abandon=True)
        self.assertTrue(any('terminate-instances' in c for c in calls))

    def test_finish_deletes_only_detached_job_volumes(self):
        rc, calls = self._finish([], [{'VolumeId': 'v-free', 'State': 'available'}, {'VolumeId': 'v-busy', 'State': 'in-use'}], [], True)
        dels = [c for c in calls if 'delete-volume' in c]
        self.assertEqual(len(dels), 1)
        self.assertIn('v-free', dels[0])

    def test_finish_dry_run_writes_nothing(self):
        rc, calls = self._finish(['i-1'], [{'VolumeId': 'v', 'State': 'available'}], [], False, go=False)
        self.assertTrue(all(c.split()[6].startswith('describe') for c in calls))

    def test_cost_log_roundtrip(self):
        p = os.path.join(tempfile.mkdtemp(), 'c.csv')
        C.append_cost({'notebook': 'R00', 'estimated_usd': '1.5'}, p)
        C.append_cost({'notebook': 'R01', 'estimated_usd': '2', 'actual_usd': '1'}, p)
        self.assertEqual(C.spent_estimate(C.read_cost(p)), 2.5)


if __name__ == '__main__':
    unittest.main()
