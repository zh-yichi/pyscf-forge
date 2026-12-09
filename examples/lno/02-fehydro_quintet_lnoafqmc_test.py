#!/usr/bin/env python

'''
Small test of trot's LNO-AFQMC (trot.lnoafqmc.LnoAfqmcMixed) with the fast construction
of the MP2 density matrices of the LNOs, on one fragment of the quintet [Fe(H2O)6]2+ of
01-fehydro_quintet_lnomp2.py at one LNO threshold, with few walkers and blocks.

trot builds the local active space with its own make_las (trot/lnoafqmc/las.py), which
calls pyscf.lno.ulno.make_lo_rdm1_1h_df_fast unless the fast_las attribute of the LNO
object is False. Here the fragment is run twice, with the same seed:
    old   the original ulno.make_lo_rdm1_1h_df (put in place of the fast function for
          the run, since LnoAfqmcMixed makes the LNO object itself)
    new   trot as it is, i.e. ulno.make_lo_rdm1_1h_df_fast

The mean field is read from 01-fehydro_quintet_mf.chk (run 01-fehydro_quintet_lnomp2.py
first); no SCF is run.

    python -u 02-fehydro_quintet_lnoafqmc_test.py [fragment index, default 1] \\
        > 02-fehydro_quintet_lnoafqmc_test.out

Environment variables (defaults): TROT_PATH, THRESH (1e-5), N_WALKERS (50),
N_EQL_BLOCKS (10), N_BLOCKS (50), SEED (7)
'''

import json
import os
import sys
import time

TROT_PATH = os.environ.get('TROT_PATH', '/home/sharmagroup/sharmagroup/trot_lab/trot_work')
sys.path.insert(0, TROT_PATH)
# before jax is imported: selects the allocator that hands device memory back
import trot.lnoafqmc  # noqa: F401

import numpy as np
from pyscf import scf, lib
from pyscf.lno import ulno
from trot.lnoafqmc import LnoAfqmcMixed, iao_fragment

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # the files are next to this script
NAME = '02-fehydro_quintet_lnoafqmc_test'
IFRAG = int(sys.argv[1]) if len(sys.argv) > 1 else 1
THRESH = float(os.environ.get('THRESH', 1e-5))
N_WALKERS = int(os.environ.get('N_WALKERS', 50))
N_EQL_BLOCKS = int(os.environ.get('N_EQL_BLOCKS', 10))
N_BLOCKS = int(os.environ.get('N_BLOCKS', 50))
SEED = int(os.environ.get('SEED', 7))

# the mean field of example 01, read as it is
chkfile = '01-fehydro_quintet_mf.chk'
mol = lib.chkfile.load_mol(chkfile)
mol.verbose = 3
mol.max_memory = 16000
mf = scf.UHF(mol).density_fit().x2c()
mf.__dict__.update(lib.chkfile.load(chkfile, 'scf'))
e_chk = mf.e_tot
e_new = mf.energy_tot(mf.make_rdm1())
print(f'UHF energy: chk = {e_chk:.10f}  recomputed = {e_new:.10f}', flush=True)
assert abs(e_new - e_chk) < 1e-6

nfrozen = 11  # Fe 1s2s2p, O 1s
lo_coeff, frag_list, frag_name = iao_fragment(mf, nfrozen)
print(f'fragments: {frag_name}; running fragment {IFRAG} ({frag_name[IFRAG]})', flush=True)

rdm1_old = ulno.make_lo_rdm1_1h_df
rdm1_new = ulno.make_lo_rdm1_1h_df_fast
ncall = {'old': 0, 'new': 0}

def rdm1_old_counted(*args):
    ncall['old'] += 1
    return rdm1_old(*args)

def rdm1_new_counted(*args):
    ncall['new'] += 1
    return rdm1_new(*args)

results = {}
for label, rdm1 in (('old', rdm1_old_counted), ('new', rdm1_new_counted)):
    print(f'\n######## {label}: LAS from {"make_lo_rdm1_1h_df_fast" if label == "new" else "make_lo_rdm1_1h_df"}'
          ' ########', flush=True)
    ulno.make_lo_rdm1_1h_df_fast = rdm1  # what trot's make_las calls
    t0 = time.perf_counter()
    lno = LnoAfqmcMixed(
        mf,
        lo_coeff,
        frag_list,
        frag_name=frag_name,
        run_frag=[IFRAG],
        lno_thresh=THRESH,
        nfrozen=nfrozen,
        trial='upt2ccsd',
        pipeline=False,
        n_walkers=N_WALKERS,
        n_eql_blocks=N_EQL_BLOCKS,
        n_blocks=N_BLOCKS,
        seed=SEED,
    )
    lno.kernel()
    ulno.make_lo_rdm1_1h_df_fast = rdm1_new
    results[label] = dict(
        las_size=np.asarray(lno.lno_size).ravel().tolist(),
        las_nocc=np.asarray(lno.lno_nocc).ravel().tolist(),
        e_mp2=float(np.sum(lno.lno_emp)), e_ccsd=float(np.sum(lno.lno_ecc)),
        e_qmc=float(np.sum(lno.lno_eqmc)), e_qmc_err=float(np.sum(lno.lno_eqmc_err)),
        t_total=time.perf_counter() - t0, n_rdm1_calls=ncall[label])
    assert ncall[label] == 1, ncall

o, n = results['old'], results['new']
lines = [f'[Fe(H2O)6]2+ quintet, LNO-AFQMC/upt2CCSD test: fragment {IFRAG} ({frag_name[IFRAG]}), lno_thresh = '
         f'[{THRESH*10:.0e}, {THRESH:.0e}], {N_WALKERS} walkers, {N_EQL_BLOCKS} + {N_BLOCKS} blocks, seed {SEED}',
         'old = make_lo_rdm1_1h_df, new = trot as it is (make_lo_rdm1_1h_df_fast); fragment energies in Ha',
         f'{"":>4} {"LAS (alpha, beta)":>18} {"nocc":>10} {"E(LNO-MP2)":>16} {"E(LNO-CCSD)":>16} {"E(LNO-AFQMC)":>16}'
         f' {"error":>10} {"time/s":>8}']
for label, r in results.items():
    lines.append(f'{label:>4} {str(tuple(r["las_size"])):>18} {str(tuple(r["las_nocc"])):>10} {r["e_mp2"]:>16.10f}'
                 f' {r["e_ccsd"]:>16.10f} {r["e_qmc"]:>16.8f} {r["e_qmc_err"]:>10.2e} {r["t_total"]:>8.1f}')
lines.append(f'{"diff":>4} {"":>18} {"":>10} {n["e_mp2"]-o["e_mp2"]:>16.1e} {n["e_ccsd"]-o["e_ccsd"]:>16.1e}'
             f' {n["e_qmc"]-o["e_qmc"]:>16.1e}')
summary = '\n'.join(lines)
print('\n' + summary)
with open(NAME + '.txt', 'w') as f:
    f.write(summary + '\n')
with open(NAME + '.json', 'w') as f:
    json.dump(dict(ifrag=IFRAG, frag_name=frag_name[IFRAG], thresh=THRESH, n_walkers=N_WALKERS,
                   n_eql_blocks=N_EQL_BLOCKS, n_blocks=N_BLOCKS, seed=SEED, results=results), f, indent=1)
