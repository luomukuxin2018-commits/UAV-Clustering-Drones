"""Q60 root-indexed model and warm-start conversion. highspy is imported only by solve."""
from collections import deque
import re
import time
from pathlib import Path
import numpy as np
from bhcm.maintenance2 import Model
from bhcm.vendor.validation import validate_partition


def build_model(a, lo, hi, H, k):
    n = len(a)
    optimize_hops = True
    nb=[list(map(int,np.flatnonzero(a[v]))) for v in range(n)];dist=np.full((n,n),H+1,int)
    for h in range(n):
        dist[h,h]=0;q=deque([h])
        while q:
            u=q.popleft()
            if dist[h,u]>=H:continue
            for v in nb[u]:
                if dist[h,v]>dist[h,u]+1:dist[h,v]=dist[h,u]+1;q.append(v)
    x={(h,h):h for h in range(n)};nv=n
    for h in range(n):
        for v in range(n):
            if 0<dist[h,v]<=H:x[v,h]=nv;nv+=1
    layer={}
    for (v,h),j in x.items():
        if dist[h,v]>=2:
            for t in range(int(dist[h,v]),H):layer[v,h,t]=nv;nv+=1
    def reach(v,h,t):
        if v==h:return h
        if (v,h) not in x or t<dist[h,v]:return None
        if dist[h,v]==1 or t==H:return x[v,h]
        return layer.get((v,h,t))
    model=Model(nv);objective=np.zeros(nv)
    model.row([(h,1) for h in range(n)],k,k)
    for v in range(n):model.row([(j,1) for (u,h),j in x.items() if u==v],1,1)
    for h in range(n):
        cols=[(j,1) for (v,r),j in x.items() if r==h]
        model.row(cols+[(h,-lo)],lo=0);model.row(cols+[(h,-hi)],hi=0)
        for v in range(n):
            if v==h or (v,h) not in x:continue
            j=x[v,h];model.row([(j,1),(h,-1)],hi=0)
            if optimize_hops:
                objective[j]+=H
                for t in range(1,H):
                    q=reach(v,h,t)
                    if q is not None:objective[q]-=1
            if dist[h,v]<=1:continue
            for t in range(int(dist[h,v]),H+1):
                q=reach(v,h,t)
                if t<H:model.row([(q,1),(j,-1)],hi=0)
                previous=reach(v,h,t-1)
                if previous is not None:model.row([(q,1),(previous,-1)],lo=0)
                parents=[reach(u,h,t-1) for u in nb[v]]
                model.row([(q,1)]+[(p,-1) for p in parents if p is not None],hi=0)
    return model, objective, x, layer


def warm_vector(a, part, model, objective, x, layer, lo, hi, H, k):
    valid = validate_partition(a, part, lo, hi, H, k)
    assert valid.valid, valid.errors
    values = np.zeros(model.n)
    for cluster in part:
        h = cluster['head']
        members = set(cluster['members'])
        distance = {h: 0}
        queue = deque([h])
        while queue:
            u = queue.popleft()
            for v in members:
                if a[u, v] and v not in distance:
                    distance[v] = distance[u] + 1
                    queue.append(v)
        for v in members:
            values[x[v, h]] = 1
        for (v, head, t), j in layer.items():
            if head == h and v in members and distance[v] <= t:
                values[j] = 1
    activity = model.matrix() @ values
    assert np.all(activity >= np.asarray(model.lo))
    assert np.all(activity <= np.asarray(model.hi))
    assert np.all((values == 0) | (values == 1))
    assert objective @ values == valid.distance_sum
    return values


def partition(values, x, n):
    return [dict(head=h, members=[v for v in range(n)
            if (v, h) in x and values[x[v, h]] > .5])
            for h in range(n) if values[h] > .5]


def solve(a, lo, hi, H, k, timeout, start_part, logfile):
    import highspy as hs
    begin = time.perf_counter()
    model, objective, x, layer = build_model(a, lo, hi, H, k)
    mat = model.matrix()
    solver = hs.Highs()
    for key, value in [('threads', 1), ('mip_rel_gap', 0.), ('random_seed', 0),
                       ('log_to_console', False), ('log_file', str(logfile))]:
        assert solver.setOptionValue(key, value) == hs.HighsStatus.kOk
    lp = hs.HighsLp()
    lp.num_col_, lp.num_row_ = model.n, len(model.lo)
    lp.col_cost_ = objective
    lp.col_lower_, lp.col_upper_ = np.zeros(model.n), np.ones(model.n)
    lp.row_lower_, lp.row_upper_ = model.lo, model.hi
    lp.integrality_ = [hs.HighsVarType.kInteger] * model.n
    lp.a_matrix_.format_ = hs.MatrixFormat.kColwise
    lp.a_matrix_.num_col_, lp.a_matrix_.num_row_ = model.n, len(model.lo)
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = mat.indptr, mat.indices, mat.data
    assert solver.passModel(lp) == hs.HighsStatus.kOk
    events = []
    start = None
    if start_part is not None:
        values = warm_vector(a, start_part, model, objective, x, layer, lo, hi, H, k)
        J = int(objective @ values)
        start = dict(J=J, vector_feasible=True, set_solution_status=None, acceptance_log=None)
        events.append(dict(t=0., J=J, partition=start_part, source='A1_input'))
        code = solver.setSolution(model.n, np.arange(model.n, dtype=np.int32), values)
        assert code == hs.HighsStatus.kOk
        start['set_solution_status'] = str(code)
        assert events[0]['J'] <= J

    def incumbent(kind, message, data, data_in, user_data):
        t = time.perf_counter() - begin
        part = partition(data.mip_solution, x, len(a))
        v = validate_partition(a, part, lo, hi, H, k)
        assert v.valid, v.errors
        events.append(dict(t=t, J=int(v.distance_sum), partition=part, source='highspy_callback'))

    assert solver.setCallback(incumbent, None) == hs.HighsStatus.kOk
    assert solver.startCallback(hs.cb.kCallbackMipImprovingSolution) == hs.HighsStatus.kOk
    build = time.perf_counter() - begin
    if build >= timeout:
        return dict(status='timeout', wall_time=build, build_time=build, solve_time=0.,
                    proof_time=None, events=events, start=start, solver_status='construction_budget',
                    n_variables=model.n, n_constraints=len(model.lo), timeout_s=timeout)
    assert solver.setOptionValue('time_limit', timeout - build) == hs.HighsStatus.kOk
    solver.run()
    end = time.perf_counter() - begin
    status = solver.getModelStatus()
    # Unexpected solver states are errors, never recoded as a timeout or infeasibility.
    state = {hs.HighsModelStatus.kOptimal: 'optimal', hs.HighsModelStatus.kInfeasible: 'infeasible',
             hs.HighsModelStatus.kTimeLimit: 'timeout'}[status]
    info = solver.getInfo()
    if info.primal_solution_status == hs.SolutionStatus.kSolutionStatusFeasible:
        part = partition(solver.getSolution().col_value, x, len(a))
        v = validate_partition(a, part, lo, hi, H, k)
        assert v.valid, v.errors
        if state == 'optimal':
            assert abs(info.objective_function_value - v.distance_sum) <= 1e-6
        events.append(dict(t=end, J=int(v.distance_sum), partition=part, source='highspy_final'))
    if start is not None:
        text = Path(logfile).read_text(encoding='utf-8')
        assessment = text.split('Assessing feasibility of MIP', 1)[1].split('Presolving model', 1)[0]
        for kind in ('Col', 'Integer', 'Row'):
            line = next(line for line in assessment.splitlines() if line.startswith(kind) and 'infeasibilities' in line)
            assert [float(v) for v in line.split()[-3:]] == [0., 0., 0.]
        status_line = re.search(r'(?m)^\s*Solution status\s+feasible\s*$', text).group().strip()
        start['acceptance_log'] = 'Assessing feasibility of MIP' + assessment.rstrip() + '\n' + status_line
        assert state != 'infeasible'
    proof = end if state in ('optimal', 'infeasible') else None
    return dict(status=state, wall_time=end, build_time=build, solve_time=end-build,
                proof_time=proof, events=events, start=start, solver_status=solver.modelStatusToString(status),
                n_variables=model.n, n_constraints=len(model.lo), timeout_s=timeout)
