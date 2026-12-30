"""Local experiment entry point. Each trajectory stays on one logical CPU."""
import argparse
import hashlib
import multiprocessing
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LIMIT, OUT, OLD, R, cases, initial, inputs, psutil, read, write
from timing import SOURCE, run


def run_timing(r, c, index, cpu):
    u, g, h = initial(r, c)
    directory = OUT / 'raw' / u
    tr = inputs.trace(r)
    memo = {}
    print('timing start', cpu, u, flush=True)
    ref = run(tr, r, c, u, g, h, memo=memo)
    tape = [sum(row.values()) for row in ref['segments']]
    assert len(tape) == LIMIT and max(tape) < 1
    write(directory / 'A0.json.gz', ref)
    # A/A is the null check for the exact task replay.
    null = run(tr, r, c, u, g, h, memo=memo, replay_only=True)
    assert null['frames'] == ref['frames'] and null['served'] == ref['served']
    for a, b in zip(null['events'], ref['events'], strict=True):
        assert a == dict(b, source_reused=True)
    write(directory / 'A0_replay.json.gz', null)
    cf = run(tr, r, c, u, g, h, tape=tape, memo=memo)
    write(directory / 'B0_replay.json.gz', cf)
    if index % 2:
        order = ['B1', 'A1', 'A2', 'B2']
    else:
        order = ['A1', 'B1', 'B2', 'A2']
    for label in order:
        x = run(tr, r, c, u, g, h, tape=tape if label.startswith('B') else None)
        write(directory / (label + '.json.gz'), x)
        print('timing', cpu, u, label, round(x['elapsed'], 2), flush=True)
    write(directory / 'timing_meta.json', dict(unit=u, N=r['N'], motion=r['mobility'],
          family=r['family'], degree=r['target_degree'], constraint=c, block=r['block'],
          cpu=cpu, order=order, tape=tape, unique_solver_results=len(memo)))
    print('timing done', cpu, u, flush=True)


def lane(kind, cpu, jobs):
    psutil.Process().cpu_affinity([cpu])
    assert psutil.Process().cpu_affinity() == [cpu]
    if kind == 'fairness':
        from fairness import run_fairness
    for index, r, c in jobs:
        if kind == 'timing':
            run_timing(r, c, index, cpu)
        else:
            run_fairness(r, c, cpu)


def records():
    all_cases = list(cases())
    assert len(all_cases) == len({inputs.uid(r, c) for r, c in all_cases}) == 60
    return [dict(index=i, unit=inputs.uid(r, c), trace_sha256=r['sha256'],
                 motion=r['mobility'], N=r['N'], family=r['family'],
                 degree=r['target_degree'], block=r['block'], constraint=c,
                 start_sha256=inputs.sha(inputs.RAW / inputs.uid(r, c) /
                                         'start_GL' / 'partition.json'))
            for i, (r, c) in enumerate(all_cases)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=('timing', 'fairness'))
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    available = psutil.Process().cpu_affinity()
    cpus = available[-args.workers:]
    entries = list(enumerate(cases()))
    if args.kind == 'timing':
        entries = [e for e in entries if e[1][0]['block'] == 0]
        write(OUT / 'units.json', records())
        write(OUT / 'environment.json', dict(platform=platform.platform(), python=sys.version,
              numpy=inputs.np.__version__, cpus=cpus, workers=len(cpus),
              source_file=inputs.sha(R.MQR.__file__),
              instrumented=hashlib.sha256(SOURCE.encode()).hexdigest(),
              threads={k: inputs.os.environ[k] for k in
                       ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS')}))
    bins = {cpu: [] for cpu in cpus}
    totals = dict.fromkeys(cpus, 0.0)
    ranked = []
    for index, (r, c) in entries:
        prior, prior_c = list(inputs.sample())[index % 30]
        prev = read(OLD / 'dynamic' / inputs.uid(prior, prior_c) / 'TRrs.json')
        ranked.append((prev['duration'], index, r, c))
    for weight, index, r, c in sorted(ranked, reverse=True):
        cpu = min(cpus, key=totals.__getitem__)
        bins[cpu].append((index, r, c))
        totals[cpu] += weight
    write(OUT / (args.kind + '_lanes.json'), {cpu: [inputs.uid(r, c) for _, r, c in jobs]
                                             for cpu, jobs in bins.items()})
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
        futures = {pool.submit(lane, args.kind, cpu, jobs): cpu
                   for cpu, jobs in bins.items()}
        for job in futures:
            job.result()
    print(args.kind, 'complete', round(perf_counter() - start, 2), flush=True)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
