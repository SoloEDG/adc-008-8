"""Acceptance tests for the ADC-008 top-K candidate query feature.

Drives the real native/service (Metal on macOS; built by `npm run test:native`
or scripts/build-native.sh) over the same JSONL protocol as test-service.py.

The ranking oracle is the service's own legacy full-output path: for every
vector we first obtain the exact 32 FP32 scores the fused kernel returns and
then expect the top-K response to be the stable order
(score DESC, candidate index ASC) of those exact serialized values. The
fixed-seed zero vector additionally pins the 17 exact ReLU-zero ties.

Covers the task contract:
  * only the requested K candidates are returned (no full output array);
  * ties have one stable, verifiable index-ascending order;
  * non-finite inputs are rejected with an attributable reason and the
    service keeps serving;
  * K = 0 / K = 32 (= category count) / K > 32 (rejected clearly);
  * request identity and per-request isolation, including identical scores;
  * a scaled mixed load checks order, payload volume and client/service p95;
  * replay + --top-k exercise the batch pipeline and report counters.
"""
import json
import select
import subprocess
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVICE = ROOT / 'native' / 'service'
CATEGORY_COUNT = 32
# Fixed seed=20261209 model bias has exactly these 17 negative entries, so the
# zero vector produces 17 exact +0.0 ReLU ties at these candidate indices.
ZERO_TIE_INDICES = [0, 2, 4, 6, 7, 9, 10, 11, 12, 14, 18, 19, 20, 22, 23, 28, 30]


def run_service(args, records=''):
    result = subprocess.run([str(SERVICE), *args], input=records,
                            capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise AssertionError(
            f'service exited {result.returncode}: {result.stderr}\nstdout={result.stdout[:800]}')
    return [json.loads(line) for line in result.stdout.splitlines() if line.strip()]


def records_text(requests):
    return ''.join(json.dumps(r) + '\n' for r in requests)


def replay_vector(i):
    # Same fixed rule as native/service.mm replayValue().
    return [float(int((i * 17 + k * 13) % 101) - 50) / 50.0 for k in range(64)]


def spread_vector(k):
    return [((k * 7 + 3) % 13 - 6) / 6.0 for k in range(64)]


def stable_order(scores):
    """Reference order: higher score first, exact ties by ascending index."""
    return sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))


def topk_oracle(scores, k):
    return stable_order(scores)[:k]


def split_rows(rows):
    results = {r['id']: r for r in rows if r.get('type') == 'result'}
    rejects = [r for r in rows if r.get('type') == 'reject']
    reports = [r for r in rows if r.get('type') == 'report']
    return results, rejects, reports


def p95_samples(values):
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[int(0.95 * (len(ordered) - 1))]


class TopKContractTests(unittest.TestCase):
    def test_legacy_request_without_topk_still_returns_full_output(self):
        rows = run_service(['--mode', 'stdin', '--batch', '4'],
                           records_text([{'id': 'legacy-zero', 'vector': [0.0] * 64}]))
        results, rejects, reports = split_rows(rows)
        self.assertEqual(rejects, [])
        row = results['legacy-zero']
        self.assertEqual(row['type'], 'result')
        self.assertNotIn('candidates', row)
        self.assertEqual(len(row['output']), CATEGORY_COUNT)
        # Zero input -> ReLU(bias); negative biases become exact zeros.
        self.assertEqual(sum(1 for v in row['output'] if v == 0.0), 17)
        self.assertEqual(reports[0]['completed'], 1)

    def test_topk_matches_stable_oracle_for_all_edge_counts(self):
        vectors = {'zero': [0.0] * 64, 'ones': [1.0] * 64, 'spread': spread_vector(0)}
        requests = []
        for name, vec in vectors.items():
            requests.append({'id': f'full-{name}', 'vector': vec})
            for k in (0, 1, 2, 3, 5, 20, CATEGORY_COUNT):
                requests.append({'id': f'tk-{name}-{k}', 'vector': vec, 'topK': k})
        rows = run_service(['--mode', 'stdin', '--batch', '16'], records_text(requests))
        results, rejects, report = split_rows(rows)
        self.assertEqual(rejects, [], msg=str(rejects))
        self.assertEqual(report[0]['accepted'], len(requests))
        self.assertEqual(report[0]['completed'], len(requests))
        self.assertEqual(report[0]['rejected'], 0)

        for name, vec in vectors.items():
            full = results[f'full-{name}']['output']
            self.assertEqual(len(full), CATEGORY_COUNT)
            for k in (0, 1, 2, 3, 5, 20, CATEGORY_COUNT):
                with self.subTest(vector=name, k=k):
                    row = results[f'tk-{name}-{k}']
                    self.assertEqual(row['type'], 'result')
                    self.assertEqual(row['id'], f'tk-{name}-{k}')
                    self.assertEqual(row['topK'], k)
                    self.assertEqual(row['returned'], k)
                    self.assertNotIn('output', row)  # full read-back must not be echoed
                    candidates = row['candidates']
                    self.assertEqual(len(candidates), k)
                    self.assertEqual([set(c.keys()) for c in candidates],
                                     [{'index', 'score'}] * k)
                    expected_idx = topk_oracle(full, k)
                    self.assertEqual([c['index'] for c in candidates], expected_idx)
                    # Exact float text round-trip: same FP32 values as the legacy path.
                    self.assertEqual([c['score'] for c in candidates],
                                     [full[i] for i in expected_idx])
                    for j in range(1, len(candidates)):
                        a, b = candidates[j - 1], candidates[j]
                        self.assertTrue(a['score'] > b['score']
                                        or (a['score'] == b['score'] and a['index'] < b['index']))

    def test_zero_vector_ties_have_pinned_ascending_index_order(self):
        requests = [
            {'id': 'zf', 'vector': [0.0] * 64},
            {'id': 'z20', 'vector': [0.0] * 64, 'topK': 20},
            {'id': 'z32', 'vector': [0.0] * 64, 'topK': 32},
        ]
        rows = run_service(['--mode', 'stdin', '--batch', '8'], records_text(requests))
        results, rejects, _ = split_rows(rows)
        self.assertEqual(rejects, [])
        full = results['zf']['output']
        z32 = results['z32']['candidates']
        self.assertEqual([c['index'] for c in z32], topk_oracle(full, 32))
        # All 17 exact zero ties appear in the K=32 answer, ascending by index,
        # immediately after the 15 positive scores.
        zero_tail_32 = [c for c in z32 if c['score'] == 0.0]
        self.assertEqual([c['index'] for c in zero_tail_32], ZERO_TIE_INDICES)
        self.assertEqual(len(zero_tail_32), 17)
        self.assertEqual([c['index'] for c in z32[15:]], ZERO_TIE_INDICES)
        self.assertTrue(all(c['score'] == 0.0 for c in z32[15:]))
        # K=20 keeps the 15 positive scores plus the first five zero ties.
        z20 = results['z20']['candidates']
        self.assertEqual([c['index'] for c in z20], topk_oracle(full, 20))
        self.assertEqual([c['index'] for c in z20[15:20]], ZERO_TIE_INDICES[:5])
        self.assertTrue(all(c['score'] == 0.0 for c in z20[15:]))

    def test_k_greater_than_count_negative_and_malformed_are_clear_rejects(self):
        bad = [
            ('big33', {'topK': 33}, 'topk_exceeds_categories'),
            ('big100', {'topK': 100}, 'topk_exceeds_categories'),
            ('big100000', {'topK': 100000}, 'topk_exceeds_categories'),
            ('negative', {'topK': -1}, 'invalid_topk'),
            ('fraction', {'topK': 3.5}, 'invalid_topk'),
            ('string', {'topK': '3'}, 'invalid_topk'),
            ('boolean', {'topK': True}, 'invalid_topk'),
            ('null', {'topK': None}, 'invalid_topk'),
        ]
        requests = [{'id': bid, 'vector': [0.0] * 64, **fields} for bid, fields, _ in bad]
        requests += [
            {'id': 'ok-zero', 'vector': [0.0] * 64, 'topK': 0},
            {'id': 'ok-all', 'vector': [1.0] * 64, 'topK': 32},
            {'id': 'ok-legacy', 'vector': [0.0] * 64},
        ]
        rows = run_service(['--mode', 'stdin', '--batch', '8'], records_text(requests))
        results, rejects, report = split_rows(rows)
        by_id = {r['id']: r for r in rejects}
        self.assertEqual(set(by_id), {bid for bid, _, _ in bad})
        for bid, _, reason in bad:
            self.assertEqual(by_id[bid]['type'], 'reject')
            self.assertEqual(by_id[bid]['reason'], reason, msg=bid)
            self.assertIn('topk', by_id[bid]['reason'])
        self.assertEqual(set(results), {'ok-zero', 'ok-all', 'ok-legacy'})
        self.assertEqual(results['ok-zero']['candidates'], [])
        self.assertEqual(len(results['ok-all']['candidates']), 32)
        rep = report[0]
        self.assertEqual(rep['accepted'], 3)
        self.assertEqual(rep['completed'], 3)
        self.assertEqual(rep['rejected'], len(bad))
        self.assertEqual(rep['failed'], 0)

    def test_request_field_aliases_and_cli_default(self):
        vec = replay_vector(3)
        records = records_text([
            {'id': 'alias-topK', 'vector': vec, 'topK': 3},
            {'id': 'alias-top_k', 'vector': vec, 'top_k': 3},
            {'id': 'alias-k', 'vector': vec, 'k': 2},
            {'id': 'alias-limit', 'vector': vec, 'limit': 1},
            {'id': 'alias-count', 'vector': vec, 'count': 1},
            {'id': 'full', 'vector': vec},
        ])
        rows = run_service(['--mode', 'stdin', '--batch', '8'], records)
        results, rejects, _ = split_rows(rows)
        self.assertEqual(rejects, [])
        full = results['full']['output']
        self.assertEqual([c['index'] for c in results['alias-topK']['candidates']],
                         topk_oracle(full, 3))
        self.assertEqual([c['index'] for c in results['alias-top_k']['candidates']],
                         topk_oracle(full, 3))
        self.assertEqual([c['index'] for c in results['alias-k']['candidates']],
                         topk_oracle(full, 2))
        self.assertEqual([c['index'] for c in results['alias-limit']['candidates']],
                         topk_oracle(full, 1))
        self.assertEqual([c['index'] for c in results['alias-count']['candidates']],
                         topk_oracle(full, 1))

        # --top-k acts as the default for requests that omit the field; an
        # explicit per-request topK overrides it.
        records = records_text([
            {'id': 'cli-default', 'vector': vec},
            {'id': 'cli-override', 'vector': vec, 'topK': 1},
        ])
        rows = run_service(['--mode', 'stdin', '--batch', '4', '--top-k', '2'], records)
        results, rejects, report = split_rows(rows)
        self.assertEqual(rejects, [])
        self.assertEqual(len(results['cli-default']['candidates']), 2)
        self.assertEqual([c['index'] for c in results['cli-default']['candidates']],
                         topk_oracle(full, 2))
        self.assertEqual(len(results['cli-override']['candidates']), 1)
        self.assertEqual([c['index'] for c in results['cli-override']['candidates']],
                         topk_oracle(full, 1))
        self.assertEqual(report[0]['topkRequests'], 2)
        self.assertEqual(report[0]['topkReturnedCandidates'], 3)

    def test_nonfinite_inputs_are_rejected_attributably_and_service_continues(self):
        requests = [
            {'id': 'nf-nan', 'vector': [float('nan')] * 64, 'topK': 3},
            {'id': 'nf-inf', 'vector': [float('inf')] * 64},
            {'id': 'nf-overflow', 'vector': [1e300] * 64, 'topK': 3},
            {'id': 'after-nf', 'vector': [0.0] * 64, 'topK': 2},
        ]
        # json.dumps emits the non-strict NaN/Infinity tokens by design; the
        # service recovers the id and classifies them as nonfinite_vector.
        rows = run_service(['--mode', 'stdin', '--batch', '4'], records_text(requests))
        results, rejects, report = split_rows(rows)
        by_id = {r['id']: r for r in rejects}
        self.assertEqual(set(by_id), {'nf-nan', 'nf-inf', 'nf-overflow'})
        for rid in ('nf-nan', 'nf-inf', 'nf-overflow'):
            self.assertEqual(by_id[rid]['reason'], 'nonfinite_vector', msg=rid)
        self.assertEqual([c['index'] for c in results['after-nf']['candidates']], [8, 17])
        rep = report[0]
        self.assertEqual(rep['accepted'], 1)
        self.assertEqual(rep['completed'], 1)
        self.assertEqual(rep['rejected'], 3)
        self.assertEqual(rep['failed'], 0)

    def test_identical_scores_across_requests_never_share_order_state(self):
        vectors = {'A': [0.0] * 64, 'B': [1.0] * 64, 'C': replay_vector(5)}
        requests = [{'id': f'full-{name}', 'vector': vec} for name, vec in vectors.items()]
        sequence = [
            ('iso-1', 'A', 3), ('iso-2', 'B', 3), ('iso-3', 'A', 5),
            ('iso-4', 'B', 0), ('iso-5', 'A', 3), ('iso-6', 'C', 4),
            ('iso-7', 'A', 0), ('iso-8', 'B', 3),
        ]
        for rid, name, k in sequence:
            requests.append({'id': rid, 'vector': vectors[name], 'topK': k})
        rows = run_service(['--mode', 'stdin', '--batch', '16'], records_text(requests))
        results, rejects, report = split_rows(rows)
        self.assertEqual(rejects, [], msg=str(rejects))
        full = {name: results[f'full-{name}']['output'] for name in vectors}
        for rid, name, k in sequence:
            row = results[rid]
            self.assertEqual([c['index'] for c in row['candidates']],
                             topk_oracle(full[name], k), msg=rid)
        # Two independent requests with identical scores and K must agree exactly
        # without any shared/cached sort result.
        self.assertEqual(results['iso-1']['candidates'], results['iso-5']['candidates'])
        self.assertEqual([c['index'] for c in results['iso-2']['candidates']],
                         [c['index'] for c in results['iso-8']['candidates']])
        # K=0 requests return empty even after ranking other requests.
        self.assertEqual(results['iso-4']['candidates'], [])
        self.assertEqual(results['iso-7']['candidates'], [])
        self.assertEqual(report[0]['completed'], len(requests))

    def test_open_stream_topk_responds_before_eof(self):
        proc = subprocess.Popen([str(SERVICE), '--mode', 'stdin', '--batch', '4'],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)
        try:
            first = {'id': 'open-top', 'vector': [0.0] * 64, 'topK': 3}
            proc.stdin.write(json.dumps(first) + '\n')
            proc.stdin.flush()
            ready, _, _ = select.select([proc.stdout], [], [], 10)
            self.assertTrue(ready, 'top-K response should arrive while stdin stays open')
            row = json.loads(proc.stdout.readline())
            self.assertEqual(row['type'], 'result')
            self.assertEqual(row['id'], 'open-top')
            self.assertEqual([c['index'] for c in row['candidates']], [8, 17, 25])
            proc.stdin.write(json.dumps({'id': 'open-second', 'vector': [1.0] * 64, 'topK': 1}) + '\n')
            proc.stdin.close()
            remaining = [json.loads(line) for line in proc.stdout if line.strip()]
            self.assertEqual(proc.wait(timeout=15), 0, proc.stderr.read())
            result_ids = {r['id'] for r in remaining if r.get('type') == 'result'}
            self.assertEqual(result_ids, {'open-second'})
            second = next(r for r in remaining if r.get('id') == 'open-second')
            self.assertEqual([c['index'] for c in second['candidates']], [8])
            report = remaining[-1]
            self.assertEqual(report['type'], 'report')
            self.assertEqual(report['completed'], 2)
            self.assertEqual(report['topkRequests'], 2)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            for stream in (proc.stdout, proc.stderr, proc.stdin):
                try:
                    stream.close()
                except Exception:
                    pass

    def test_scaled_load_order_volume_and_p95(self):
        n = 96
        k = 3
        proc = subprocess.Popen([str(SERVICE), '--mode', 'stdin', '--batch', '16'],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, bufsize=1)
        rows = []
        raw_lines = {}
        recv_times = {}

        def reader():
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                rows.append(row)
                if row.get('type') == 'result':
                    raw_lines[row['id']] = line
                    recv_times[row['id']] = time.monotonic()

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        send_times = {}
        try:
            for i in range(n):
                vec = replay_vector(i)
                for rid, payload in ((f'L{i}', {'id': f'L{i}', 'vector': vec}),
                                     (f'T{i}', {'id': f'T{i}', 'vector': vec, 'topK': k})):
                    send_times[rid] = time.monotonic()
                    proc.stdin.write(json.dumps(payload) + '\n')
                    proc.stdin.flush()
            proc.stdin.close()
            thread.join(timeout=60)
            self.assertFalse(thread.is_alive(), 'reader did not finish')
            rc = proc.wait(timeout=30)
            err = proc.stderr.read()
            self.assertEqual(rc, 0, err)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

        results, rejects, reports = split_rows(rows)
        self.assertEqual(rejects, [], msg=str(rejects[:3]))
        self.assertEqual(len(results), 2 * n)
        report = reports[0]
        self.assertEqual(report['accepted'], 2 * n)
        self.assertEqual(report['completed'], 2 * n)
        self.assertEqual(report['failed'], 0)
        self.assertEqual(report['topkRequests'], n)
        self.assertEqual(report['topkReturnedCandidates'], n * k)
        self.assertGreater(report['p95LatencyMs'], 0)
        self.assertLess(report['p95LatencyMs'], 500.0,
                        msg=f"service p95 {report['p95LatencyMs']}ms exceeds loose guard")

        # Every top-K answer is the exact stable top-K of the paired full output.
        client_latencies = []
        legacy_bytes = topk_bytes = 0
        for i in range(n):
            full = results[f'L{i}']['output']
            tk = results[f'T{i}']
            self.assertEqual([c['index'] for c in tk['candidates']], topk_oracle(full, k), msg=i)
            self.assertEqual([c['score'] for c in tk['candidates']],
                             [full[j] for j in topk_oracle(full, k)])
            legacy_line = raw_lines[f'L{i}']
            topk_line = raw_lines[f'T{i}']
            legacy_bytes += len(legacy_line)
            topk_bytes += len(topk_line)
            # The lean K=3 envelope is strictly smaller than the full 32-value line.
            self.assertLess(len(topk_line), len(legacy_line), msg=f'payload not reduced for request {i}')
            client_latencies.append((recv_times[f'T{i}'] - send_times[f'T{i}']) * 1000.0)

        client_p95 = p95_samples(client_latencies)
        self.assertLess(client_p95, 3000.0, msg=f'client p95 {client_p95}ms guard')
        ratio = topk_bytes / legacy_bytes
        self.assertLess(ratio, 0.85, msg=f'topK/full byte ratio {ratio:.3f} too high')
        print(f'\n[topk load] n={n} k={k}: serviceP95={report["p95LatencyMs"]:.3f}ms '
              f'clientP95={client_p95:.3f}ms batches={report["batches"]} '
              f'legacyBytes={legacy_bytes} topkBytes={topk_bytes} ratio={ratio:.3f}')

    def test_replay_traces_carry_topk_through_batch_pipeline(self):
        burst = run_service(['--mode', 'replay', '--trace', 'burst', '--batch', '16',
                             '--summary-only', '--top-k', '5'])
        self.assertEqual(len(burst), 1)
        rep = burst[0]
        self.assertEqual(rep['trace'], 'burst')
        self.assertEqual(rep['accepted'], 128)
        self.assertEqual(rep['completed'], 128)
        self.assertEqual(rep['rejected'], 0)
        self.assertEqual(rep['failed'], 0)
        self.assertEqual(rep['candidateCount'], CATEGORY_COUNT)
        self.assertEqual(rep['topkRequests'], 128)
        self.assertEqual(rep['topkReturnedCandidates'], 128 * 5)
        self.assertEqual(sum(rep['batchSizes']), 128)
        self.assertGreater(rep['p95LatencyMs'], 0)

        sparse_zero = run_service(['--mode', 'replay', '--trace', 'sparse', '--batch', '16',
                                   '--summary-only', '--top-k', '0'])
        rep0 = sparse_zero[0]
        self.assertEqual(rep0['accepted'], 20)
        self.assertEqual(rep0['completed'], 20)
        self.assertEqual(rep0['topkRequests'], 20)
        self.assertEqual(rep0['topkReturnedCandidates'], 0)

    def test_invalid_cli_topk_exits_nonzero(self):
        for bad in ('33', '-1', 'abc', '1.5'):
            proc = subprocess.run([str(SERVICE), '--mode', 'stdin', '--top-k', bad],
                                  input='', capture_output=True, text=True, timeout=30)
            self.assertNotEqual(proc.returncode, 0, msg=f'--top-k {bad} must fail')
            self.assertIn('top-k', proc.stderr)


if __name__ == '__main__':
    unittest.main(verbosity=2)
