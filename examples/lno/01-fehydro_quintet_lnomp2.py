#!/usr/bin/env python

'''
LNO-MP2 for the high-spin (quintet) [Fe(H2O)6]2+, with the two constructions of the
local active space (LAS) of the fragments compared.

sf-X2C DF-UHF, cc-pwCVTZ-DK on Fe and cc-pVDZ-DK on O and H (246 basis functions),
frozen core of Fe 1s2s2p and O 1s (11 orbitals), so Fe 3s3p is correlated.

Steps:
    1. UHF (with an internal stability check)
    2. canonical DF-UMP2
    3. LNO-MP2 for the LNO thresholds 1e-5, 3e-6, 1e-6 and 3e-7 on the virtual LNOs
       (10 times that on the occupied LNOs). Each threshold is run twice:
           fast_las = False   the MP2 density matrices of the LNOs as in the original code
           fast_las = True    the same matrices from one pass over the amplitudes

The local orbitals and the fragments are chosen by the first argument:
    iao (default)   IAOs and fragments of trot.lnoafqmc.iao_fragment(mf, nfrozen): one
                    fragment for Fe and one for each water, each with the alpha and the
                    beta IAOs of its atoms. The reference basis of the IAOs is made of
                    free-atom sf-X2C HF orbitals, since the basis is not a cc-pVXZ one.
                    trot is taken from TROT_PATH.
    pm              one fragment per Pipek-Mezey orbital of each spin

    python -u 01-fehydro_quintet_lnomp2.py iao > 01-fehydro_quintet_lnomp2_iao.out
    python -u 01-fehydro_quintet_lnomp2.py pm  > 01-fehydro_quintet_lnomp2_pm.out

Files written next to this script (<frag> = iao or pm):
    01-fehydro_quintet_mf.chk                the UHF solution (initial guess if present)
    01-fehydro_quintet_lnomp2_<frag>.json    all the numbers, fragment by fragment
    01-fehydro_quintet_lnomp2_<frag>.txt     the summary table
'''

import json
import os
import sys
import time

import numpy as np
from pyscf import gto, scf, mp, lo, lib
from pyscf.lno import ULNOCCSD, ulno
from pyscf.lno.ulnoccsd import UCCSD, get_maskact, get_fragment_energy

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # the outputs are next to this script
NAME = '01-fehydro_quintet'
THRESHS = [1e-5, 3e-6, 1e-6, 3e-7]
FRAG = sys.argv[1] if len(sys.argv) > 1 else 'iao'
assert FRAG in ('iao', 'pm')
TROT_PATH = os.environ.get('TROT_PATH', '/home/sharmagroup/sharmagroup/trot_lab/trot_work')

atomstring = '''
Fe -0.64147387529051 0.51990405379180 0.11450483185168
O 0.33915564253394 2.18819453520299 -0.84159903476570
H 0.65823736209818 2.99799985286513 -0.40575899522591
O -1.29914529040912 -0.20924466129350 -1.80322550106302
H -2.11419692217693 0.03267722517314 -2.27701147100162
O 0.01237770373627 1.24396717111997 2.03533113813669
H 0.83097217272839 1.00756306178418 2.50577204385612
O -1.62284672685044 -1.15048542622041 1.07007991103536
H -1.94592790838151 -1.95766677806096 0.63237073377438
O -2.41866907277644 1.66373032346654 0.25658821238371
H -2.55381601393967 2.56024091790599 -0.09930153080408
O 1.13404022498401 -0.62623224778001 -0.02436092147139
H 1.26370551457750 -1.52400168391753 0.33034524187694
H -3.28110369794222 1.35873477131317 0.59094893393907
H -0.81032015579443 -0.82248643308581 -2.37966496653734
H 1.99795010138314 -0.32692539271158 -0.36001715946551
H 0.57998322602479 2.26642229799559 -1.78148703231078
H -0.47668197075682 1.85673194452426 2.61208351578631
H -1.85653031374812 -1.23356353207299 2.011352050005
'''

mol = gto.M(atom = atomstring,
            basis = {
                'default': 'cc-pvdz-dk',
                'Fe': 'cc-pwCVTZ-DK'
                },
            verbose=4,
            unit='angstrom',
            symmetry=0,
            charge=2,
            spin=4,
            max_memory=16000,
            )

#
# 1. UHF
#
mf = scf.UHF(mol).density_fit().x2c()
chkfile = NAME + '_mf.chk'
dm0 = None
if os.path.exists(chkfile):
    dm0 = mf.from_chk(chkfile)
mf.chkfile = chkfile
t0 = time.perf_counter()
mf.kernel(dm0)
for cycle in range(5):  # follow the internal instabilities, if any
    mo1, _, stable, _ = mf.stability(return_status=True)
    if stable:
        break
    mf.kernel(mf.make_rdm1(mo1, mf.mo_occ))
else:
    raise RuntimeError('UHF is still unstable')
t_scf = time.perf_counter() - t0
assert mf.converged
ss, mult = mf.spin_square()
print(f'E(UHF) = {mf.e_tot:.10f}  <S^2> = {ss:.6f}  2S+1 = {mult:.6f}  ({t_scf:.1f} s)', flush=True)

#
# 2. canonical MP2, frozen core of pyscf (Fe 1s2s2p, O 1s)
#
t0 = time.perf_counter()
mmp = mp.UMP2(mf).set_frozen()
frozen = mmp.frozen
mmp.kernel(with_t2=False)
t_mp2 = time.perf_counter() - t0
print(f'frozen orbitals: {frozen}')
print(f'E(UMP2) = {mmp.e_tot:.10f}  E_corr = {mmp.e_corr:.10f}  ({t_mp2:.1f} s)', flush=True)

#
# 3. LNO-MP2
#
class ULNOMP2(ULNOCCSD):
    ''' LNO-MP2: the fragment problem stops at the MP2 amplitudes. The wall time of
    the two steps of each fragment and the size of its LAS are kept.
    '''
    def reset_stat(self):
        self.t_las, self.t_imp, self.las_size = [], [], []

    def make_las(self, eris, orbloc, lno_type, lno_param):
        t0 = time.perf_counter()
        out = ulno.make_las(self, eris, orbloc, lno_type, lno_param)
        self.t_las.append(time.perf_counter() - t0)
        nmo = [x.shape[1] for x in out[0]]
        self.las_size.append([n - np.size(f) if np.ndim(f) else n for n, f in zip(nmo, out[1])])
        return out

    def impurity_solve(self, mf, mo_coeff, uocc_loc, eris, frozen=None, log=None):
        t0 = time.perf_counter()
        mo_occ = self.mo_occ
        frozen, maskact = get_maskact(frozen, [mo_occ[0].size, mo_occ[1].size])
        mcc = UCCSD(mf, mo_coeff=mo_coeff, frozen=frozen).set(verbose=self.verbose_imp)
        mcc._s1e = self._s1e
        mcc._h1e = self._h1e
        mcc._vhf = self._vhf
        imp_eris = mcc.ao2mo()
        t1, t2 = mcc.init_amps(eris=imp_eris)[1:]
        prjlo = [uocc_loc[0].T.conj(), uocc_loc[1].T.conj()]
        e_pt2 = get_fragment_energy(imp_eris, t1, t2, prjlo)
        zero = lib.tag_array(0., spin_comp=np.zeros(2))
        self.t_imp.append(time.perf_counter() - t0)
        return (e_pt2, zero, 0.), f'E_corr(MP2) = {e_pt2:.15g}'

    def _finalize(self):
        return self


def pm(mol, orb):
    mlo = lo.PipekMezey(mol, orb).set(verbose=3)
    lo_coeff = mlo.kernel()
    while True:  # jacobi sweeps until PM does not leave the minimum
        lo_coeff, stable = mlo.stability_jacobi(return_status=True)
        if stable:
            break
        mlo = lo.PipekMezey(mol, lo_coeff).set(verbose=3)
        mlo.init_guess = None
        lo_coeff = mlo.kernel()
    return lo_coeff

if FRAG == 'iao':
    sys.path.insert(0, TROT_PATH)
    from trot.lnoafqmc import fragments
    print(f'IAO fragments from {fragments.__file__}')
    orbloc, frag_lolist, frag_name = fragments.iao_fragment(mf, frozen)
    frag_lolist = [[[int(i) for i in idx] for idx in frag] for frag in frag_lolist]
else:
    nocc = mol.nelec
    orbloc = [pm(mol, mf.mo_coeff[s][:,frozen:nocc[s]]) for s in range(2)]
    # one fragment for each alpha LO, then one for each beta LO
    frag_lolist = ([[[i],[]] for i in range(orbloc[0].shape[1])] +
                   [[[],[i]] for i in range(orbloc[1].shape[1])])
    frag_name = ([f'a{i}' for i in range(orbloc[0].shape[1])] +
                 [f'b{i}' for i in range(orbloc[1].shape[1])])
print(f'{len(frag_lolist)} {FRAG} fragments: {frag_name}')
print(f'number of LOs (alpha, beta) per fragment: {[(len(f[0]), len(f[1])) for f in frag_lolist]}', flush=True)

mlno = ULNOMP2(mf, orbloc, frag_lolist, lno_type=['1h','1h'], frozen=frozen).set(verbose=3)
mlno.verbose_imp = 0
t0 = time.perf_counter()
eris = mlno.ao2mo()
t_ao2mo = time.perf_counter() - t0
print(f'LNO: {len(frag_lolist)} fragments  nocc = {eris.nocc}  nvir = {eris.nvir}  naux = {eris.naux}'
      f'  ({type(eris).__name__}, {t_ao2mo:.1f} s)', flush=True)

runs = []
for thresh in THRESHS:
    for fast_las in (False, True):
        mlno.lno_thresh = [thresh*10, thresh]
        mlno.fast_las = fast_las
        mlno.reset_stat()
        t0 = time.perf_counter()
        mlno.kernel(eris=eris)
        t_tot = time.perf_counter() - t0
        las = np.array(mlno.las_size)
        runs.append(dict(thresh=thresh, lno_thresh=mlno.lno_thresh, fast_las=fast_las,
                         e_corr=float(mlno.e_corr_pt2), efrag=mlno.efrag_pt2.tolist(),
                         las_size=las.tolist(), t_las=mlno.t_las, t_imp=mlno.t_imp, t_tot=t_tot))
        print(f'thresh = {thresh:.0e}  fast_las = {fast_las!s:5}  E_corr(LNO-MP2) = {mlno.e_corr_pt2:.10f}'
              f'  max LAS (alpha, beta) = ({las[:,0].max()}, {las[:,1].max()})'
              f'  make_las {sum(mlno.t_las):7.2f} s  imp sol {sum(mlno.t_imp):7.2f} s', flush=True)

#
# summary
#
lines = [f'[Fe(H2O)6]2+ quintet, sf-X2C DF-UHF, {mol.nao} AOs, {len(frag_lolist)} {FRAG} fragments, '
         f'{lib.num_threads()} threads, max_memory = {mol.max_memory} MB',
         f'E(UHF)  = {mf.e_tot:.10f}   <S^2> = {ss:.6f}',
         f'E_corr(canonical DF-UMP2, {frozen} frozen) = {mmp.e_corr:.10f}',
         '',
         'old = fast_las False, new = fast_las True; times are wall seconds summed over the fragments',
         f'{"thresh":>7} {"max LAS":>9} {"E_corr(LNO-MP2) old":>20} {"E_corr(LNO-MP2) new":>20} {"new - old":>10}'
         f' {"LNO - canon.":>13} {"make_las old":>13} {"make_las new":>13} {"speedup":>8} {"imp sol":>8}']
for old, new in zip(runs[0::2], runs[1::2]):
    assert old['thresh'] == new['thresh'] and not old['fast_las'] and new['fast_las']
    las = np.array(new['las_size'])
    same_las = old['las_size'] == new['las_size']
    lines.append(f'{old["thresh"]:>7.0e} {str((int(las[:,0].max()), int(las[:,1].max()))):>9} {old["e_corr"]:>20.10f}'
                 f' {new["e_corr"]:>20.10f} {new["e_corr"]-old["e_corr"]:>10.1e} {new["e_corr"]-mmp.e_corr:>13.6f}'
                 f' {sum(old["t_las"]):>13.2f} {sum(new["t_las"]):>13.2f}'
                 f' {sum(old["t_las"])/sum(new["t_las"]):>8.2f} {sum(new["t_imp"]):>8.2f}'
                 + ('' if same_las else '   LAS sizes differ!'))
summary = '\n'.join(lines)
print('\n' + summary)
with open(NAME + f'_lnomp2_{FRAG}.txt', 'w') as f:
    f.write(summary + '\n')
with open(NAME + f'_lnomp2_{FRAG}.json', 'w') as f:
    json.dump(dict(e_uhf=float(mf.e_tot), s2=float(ss), frozen=frozen, e_corr_mp2=float(mmp.e_corr),
                   e_mp2=float(mmp.e_tot), nao=int(mol.nao), nocc=eris.nocc, nvir=eris.nvir,
                   naux=int(eris.naux), nfrag=len(frag_lolist), frag=FRAG, frag_name=list(frag_name),
                   frag_lolist=frag_lolist,
                   threads=lib.num_threads(), max_memory=mol.max_memory,
                   t_scf=t_scf, t_mp2=t_mp2, t_ao2mo=t_ao2mo, runs=runs), f, indent=1)
