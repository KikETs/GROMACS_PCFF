/*
 * This file is part of the GROMACS molecular simulation package.
 *
 * Copyright 1991- The GROMACS Authors
 * and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
 * Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
 *
 * GROMACS is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public License
 * as published by the Free Software Foundation; either version 2.1
 * of the License, or (at your option) any later version.
 *
 * GROMACS is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with GROMACS; if not, see
 * https://www.gnu.org/licenses, or write to the Free Software Foundation,
 * Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
 *
 * If you want to redistribute modifications to GROMACS, please
 * consider that scientific software is very special. Version
 * control is crucial - bugs must be traceable. We will be happy to
 * consider code for inclusion in the official distribution, but
 * derived work must not be called official GROMACS. Details are found
 * in the README & COPYING files - if they are missing, get the
 * official version at https://www.gromacs.org.
 *
 * To help us fund GROMACS development, we humbly ask that you cite
 * the research papers on the package. Check out https://www.gromacs.org.
 */
/*! \internal \file
 *
 * \brief This file defines low-level functions necessary for
 * computing energies and forces for listed interactions.
 *
 * \author Mark Abraham <mark.j.abraham@gmail.com>
 *
 * \ingroup module_listed_forces
 */
#include "gmxpre.h"

#include "bonded.h"

#include "config.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include <algorithm>
#include <array>
#include <filesystem>
#include <type_traits>
#include <vector>

#include "gromacs/gmxlib/nrnb.h"
#include "gromacs/listed_forces/disre.h"
#include "gromacs/listed_forces/orires.h"
#include "gromacs/math/functions.h"
#include "gromacs/math/units.h"
#include "gromacs/math/utilities.h"
#include "gromacs/mdtypes/fcdata.h"
#include "gromacs/mdtypes/mdatom.h"
#include "gromacs/pbcutil/ishift.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/pbcutil/pbc_simd.h"
#include "gromacs/simd/simd.h"
#include "gromacs/simd/simd_math.h"
#include "gromacs/simd/vector_operations.h"
#include "gromacs/topology/idef.h"
#include "gromacs/utility/arrayref.h"
#include "gromacs/utility/basedefinitions.h"
#include "gromacs/utility/enumerationhelpers.h"
#include "gromacs/utility/fatalerror.h"
#include "gromacs/utility/real.h"
#include "gromacs/utility/smalloc.h"
#include "gromacs/utility/vec.h"

#include "listed_internal.h"
#include "restcbt.h"

using namespace gmx; // TODO: Remove when this file is moved into gmx namespace

const EnumerationArray<BondedKernelFlavor, std::string> c_bondedKernelFlavorStrings = {
    "forces, using SIMD when available",
    "forces, not using SIMD",
    "forces, virial, and energy (ie. not using SIMD)",
    "forces and energy (ie. not using SIMD)"
};
namespace
{

//! Type of CPU function to compute a bonded interaction.
using BondedFunction = real (*)(int                       nbonds,
                                const t_iatom             iatoms[],
                                const t_iparams           iparams[],
                                const rvec                x[],
                                rvec4                     f[],
                                rvec                      fshift[],
                                const t_pbc*              pbc,
                                real                      lambda,
                                real*                     dvdlambda,
                                gmx::ArrayRef<const real> charge,
                                t_fcdata*                 fcd,
                                t_disresdata*             disresdata,
                                t_oriresdata*             oriresdata,
                                int*                      ddgatindex);

static inline void pcffClass2PhaseSinCos(const real phase, double* cosPhase, double* sinPhase)
{
    if (phase == 0.0_real)
    {
        *cosPhase = 1.0;
        *sinPhase = 0.0;
        return;
    }
    if (phase == static_cast<real>(M_PI) || phase == static_cast<real>(-M_PI))
    {
        *cosPhase = -1.0;
        *sinPhase = 0.0;
        return;
    }

    *cosPhase = std::cos(phase);
    *sinPhase = std::sin(phase);
}

/*! \brief Mysterious CMAP coefficient matrix */
const int cmap_coeff_matrix[] = {
    1,  0,  -3, 2,  0,  0, 0,  0,  -3, 0,  9,  -6, 2, 0,  -6, 4,  0,  0,  0, 0,  0, 0, 0,  0,
    3,  0,  -9, 6,  -2, 0, 6,  -4, 0,  0,  0,  0,  0, 0,  0,  0,  0,  0,  9, -6, 0, 0, -6, 4,
    0,  0,  3,  -2, 0,  0, 0,  0,  0,  0,  -9, 6,  0, 0,  6,  -4, 0,  0,  0, 0,  1, 0, -3, 2,
    -2, 0,  6,  -4, 1,  0, -3, 2,  0,  0,  0,  0,  0, 0,  0,  0,  -1, 0,  3, -2, 1, 0, -3, 2,
    0,  0,  0,  0,  0,  0, 0,  0,  0,  0,  -3, 2,  0, 0,  3,  -2, 0,  0,  0, 0,  0, 0, 3,  -2,
    0,  0,  -6, 4,  0,  0, 3,  -2, 0,  1,  -2, 1,  0, 0,  0,  0,  0,  -3, 6, -3, 0, 2, -4, 2,
    0,  0,  0,  0,  0,  0, 0,  0,  0,  3,  -6, 3,  0, -2, 4,  -2, 0,  0,  0, 0,  0, 0, 0,  0,
    0,  0,  -3, 3,  0,  0, 2,  -2, 0,  0,  -1, 1,  0, 0,  0,  0,  0,  0,  3, -3, 0, 0, -2, 2,
    0,  0,  0,  0,  0,  1, -2, 1,  0,  -2, 4,  -2, 0, 1,  -2, 1,  0,  0,  0, 0,  0, 0, 0,  0,
    0,  -1, 2,  -1, 0,  1, -2, 1,  0,  0,  0,  0,  0, 0,  0,  0,  0,  0,  1, -1, 0, 0, -1, 1,
    0,  0,  0,  0,  0,  0, -1, 1,  0,  0,  2,  -2, 0, 0,  -1, 1
};


/*! \brief Compute dx = xi - xj, modulo PBC if non-NULL
 *
 * \todo This kind of code appears in many places. Consolidate it */
int pbc_rvec_sub(const t_pbc* pbc, const rvec xi, const rvec xj, rvec dx)
{
    if (pbc)
    {
        return pbc_dx_aiuc(pbc, xi, xj, dx);
    }
    else
    {
        rvec_sub(xi, xj, dx);
        return c_centralShiftIndex;
    }
}

bool pcffClass2RawBondedDeltasRequested()
{
    static const bool requested = [] {
        const char* value = std::getenv("GMX_PCFF_CLASS2_RAW_DELTAS");
        return value != nullptr && *value != '\0' && std::strcmp(value, "0") != 0;
    }();
    return requested;
}

int pcffClass2RvecSub(const t_pbc* pbc, const rvec xi, const rvec xj, rvec dx)
{
    if (pcffClass2RawBondedDeltasRequested())
    {
        rvec_sub(xi, xj, dx);
        return c_centralShiftIndex;
    }
    return pbc_rvec_sub(pbc, xi, xj, dx);
}

} // namespace

//! \cond
real bond_angle(const rvec   xi,
                const rvec   xj,
                const rvec   xk,
                const t_pbc* pbc,
                rvec         r_ij,
                rvec         r_kj,
                real*        costh,
                int*         t1,
                int*         t2)
/* Return value is the angle between the bonds i-j and j-k */
{
    /* 41 FLOPS */
    real th;

    *t1 = pbc_rvec_sub(pbc, xi, xj, r_ij); /*  3		*/
    *t2 = pbc_rvec_sub(pbc, xk, xj, r_kj); /*  3		*/

    *costh = cos_angle(r_ij, r_kj); /* 25		*/
    th     = std::acos(*costh);     /* 10		*/
    /* 41 TOTAL	*/
    return th;
}

real dih_angle(const rvec   xi,
               const rvec   xj,
               const rvec   xk,
               const rvec   xl,
               const t_pbc* pbc,
               rvec         r_ij,
               rvec         r_kj,
               rvec         r_kl,
               rvec         m,
               rvec         n,
               int*         t1,
               int*         t2,
               int*         t3)
{
    *t1 = pbc_rvec_sub(pbc, xi, xj, r_ij); /*  3        */
    *t2 = pbc_rvec_sub(pbc, xk, xj, r_kj); /*  3		*/
    *t3 = pbc_rvec_sub(pbc, xk, xl, r_kl); /*  3		*/

    cprod(r_ij, r_kj, m);        /*  9        */
    cprod(r_kj, r_kl, n);        /*  9		*/
    real phi  = gmx_angle(m, n); /* 49 (assuming 25 for atan2) */
    real ipr  = iprod(r_ij, n);  /*  5        */
    real sign = (ipr < 0.0) ? -1.0 : 1.0;
    phi       = sign * phi; /*  1		*/
    /* 82 TOTAL	*/
    return phi;
}
//! \endcond


namespace
{

/*! \brief Spreads and accumulates the bonded forces to the two atoms and adds the virial contribution when needed
 *
 * \p shiftIndex is used as the periodic shift.
 */
template<BondedKernelFlavor flavor>
inline void spreadBondForces(const real bondForce,
                             const rvec dx,
                             const int  ai,
                             const int  aj,
                             rvec4*     f,
                             int        shiftIndex,
                             rvec*      fshift)
{
    for (int m = 0; m < DIM; m++) /*  15          */
    {
        const real fij = bondForce * dx[m];
        f[ai][m] += fij;
        f[aj][m] -= fij;
        if constexpr (computeVirial(flavor))
        {
            fshift[shiftIndex][m] += fij;
            fshift[c_centralShiftIndex][m] -= fij;
        }
    }
}

template<typename ForceReal>
static double pcffClass2TraceVectorNorm(const ForceReal force[DIM])
{
    return std::sqrt(static_cast<double>(force[XX]) * static_cast<double>(force[XX])
                     + static_cast<double>(force[YY]) * static_cast<double>(force[YY])
                     + static_cast<double>(force[ZZ]) * static_cast<double>(force[ZZ]));
}

static double pcffClass2TraceThreshold()
{
    const char* value = std::getenv("GMX_PCFF_CPU_CLASS2_FORCE_TRACE_THRESHOLD");
    if (value == nullptr || value[0] == '\0')
    {
        return 1.0e8;
    }

    char*        end    = nullptr;
    const double parsed = std::strtod(value, &end);
    return (end != value && parsed > 0.0) ? parsed : 1.0e8;
}

static const char* pcffClass2TracePath()
{
    static const char* path = []() -> const char* {
        const char* value = std::getenv("GMX_PCFF_CPU_CLASS2_FORCE_TRACE");
        return (value != nullptr && value[0] != '\0') ? value : nullptr;
    }();
    return path;
}

static bool pcffClass2TraceEnabled()
{
    return pcffClass2TracePath() != nullptr;
}

static double pcffClass2LinearAngleSinFloor()
{
    static const double value = [] {
        const char* envValue = std::getenv("GMX_PCFF_CLASS2_LINEAR_ANGLE_SIN_FLOOR");
        if (envValue == nullptr || envValue[0] == '\0')
        {
            return 1.0e-7;
        }

        char*        end    = nullptr;
        const double parsed = std::strtod(envValue, &end);
        return (end != envValue && parsed > 0.0) ? parsed : 1.0e-7;
    }();
    return value;
}

static bool pcffClass2DihedralDoubleAccumulationEnabled()
{
#if GMX_DOUBLE
    return false;
#else
    static const bool value = [] {
        const char* envValue = std::getenv("GMX_PCFF_CLASS2_DIHEDRAL_DOUBLE_ACCUM");
        if (envValue == nullptr || envValue[0] == '\0')
        {
            return false;
        }
        return std::atoi(envValue) != 0;
    }();
    return value;
#endif
}

static int pcffClass2DihedralMaxAtomIndex(const int nbonds, const t_iatom forceatoms[])
{
    int maxAtomIndex = -1;
    for (int n = 0; n < nbonds;)
    {
        n++; // type
        for (int atom = 0; atom < 4; atom++)
        {
            maxAtomIndex = std::max(maxAtomIndex, forceatoms[n++]);
        }
    }
    return maxAtomIndex;
}

template<typename ForceReal>
static void pcffClass2TraceInteraction(const char* label,
                                       int         type,
                                       const int   atoms[],
                                       int         natoms,
                                       const ForceReal forces[][DIM],
                                       int*        globalAtomIndex)
{
    const char* path = pcffClass2TracePath();
    if (path == nullptr)
    {
        return;
    }

    double maxForce = 0;
    for (int i = 0; i < natoms; i++)
    {
        maxForce = std::max(maxForce, pcffClass2TraceVectorNorm(forces[i]));
    }
    if (maxForce < pcffClass2TraceThreshold())
    {
        return;
    }

    FILE* fp = std::fopen(path, "a");
    if (fp == nullptr)
    {
        return;
    }

    std::fprintf(fp, "%s type=%d max_force=% .12e", label, type, static_cast<double>(maxForce));
    for (int i = 0; i < natoms; i++)
    {
        std::fprintf(fp,
                     " atom%d_local=%d atom%d_global=%d f%d=(% .12e,% .12e,% .12e)",
                     i,
                     atoms[i],
                     i,
                     glatnr(globalAtomIndex, atoms[i]),
                     i,
                     static_cast<double>(forces[i][XX]),
                     static_cast<double>(forces[i][YY]),
                     static_cast<double>(forces[i][ZZ]));
    }
    std::fprintf(fp, "\n");
    std::fclose(fp);
}

/*! \brief Morse potential bond
 *
 * By Frank Everdij. Three parameters needed:
 *
 * b0 = equilibrium distance in nm
 * be = beta in nm^-1 (actually, it's nu_e*Sqrt(2*pi*pi*mu/D_e))
 * cb = well depth in kJ/mol
 *
 * Note: the potential is referenced to be +cb at infinite separation
 *       and zero at the equilibrium distance!
 */
template<BondedKernelFlavor flavor>
real morse_bonds(int             nbonds,
                 const t_iatom   forceatoms[],
                 const t_iparams forceparams[],
                 const rvec      x[],
                 rvec4           f[],
                 rvec            fshift[],
                 const t_pbc*    pbc,
                 real            lambda,
                 real*           dvdlambda,
                 gmx::ArrayRef<const real> /*charge*/,
                 t_fcdata gmx_unused*     fcd,
                 t_disresdata gmx_unused* disresdata,
                 t_oriresdata gmx_unused* oriresdata,
                 int gmx_unused*          global_atom_index)
{
    const real one = 1.0;
    const real two = 2.0;
    real       dr, dr2, temp, omtemp, cbomtemp, fbond, vbond, vtot;
    real       b0, be, cb, b0A, beA, cbA, b0B, beB, cbB, L1;
    rvec       dx;
    int        i, ki, type, ai, aj;

    vtot = 0.0;
    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];

        b0A = forceparams[type].morse.b0A;
        beA = forceparams[type].morse.betaA;
        cbA = forceparams[type].morse.cbA;

        b0B = forceparams[type].morse.b0B;
        beB = forceparams[type].morse.betaB;
        cbB = forceparams[type].morse.cbB;

        L1 = one - lambda;            /* 1 */
        b0 = L1 * b0A + lambda * b0B; /* 3 */
        be = L1 * beA + lambda * beB; /* 3 */
        cb = L1 * cbA + lambda * cbB; /* 3 */

        ki   = pbc_rvec_sub(pbc, x[ai], x[aj], dx); /*   3          */
        dr2  = iprod(dx, dx);                       /*   5          */
        dr   = dr2 * gmx::invsqrt(dr2);             /*  10          */
        temp = std::exp(-be * (dr - b0));           /*  12          */

        if (temp == one)
        {
            /* bonds are constrainted. This may _not_ include bond constraints if they are lambda dependent */
            *dvdlambda += cbB - cbA;
            continue;
        }

        omtemp   = one - temp;                                      /*   1          */
        cbomtemp = cb * omtemp;                                     /*   1          */
        vbond    = cbomtemp * omtemp;                               /*   1          */
        fbond    = -two * be * temp * cbomtemp * gmx::invsqrt(dr2); /*   9          */
        vtot += vbond;                                              /*   1          */

        *dvdlambda += (cbB - cbA) * omtemp * omtemp
                      - (2 - 2 * omtemp) * omtemp * cb * ((b0B - b0A) * be - (beB - beA) * (dr - b0)); /* 15 */

        spreadBondForces<flavor>(fbond, dx, ai, aj, f, ki, fshift); /* 15 */
    } /*  83 TOTAL    */
    return vtot;
}

//! \cond
template<BondedKernelFlavor flavor>
real cubic_bonds(int              nbonds,
                 const t_iatom    forceatoms[],
                 const t_iparams  forceparams[],
                 const rvec       x[],
                 rvec4            f[],
                 rvec             fshift[],
                 const t_pbc*     pbc,
                 real gmx_unused  lambda,
                 real gmx_unused* dvdlambda,
                 gmx::ArrayRef<const real> /*charge*/,
                 t_fcdata gmx_unused*     fcd,
                 t_disresdata gmx_unused* disresdata,
                 t_oriresdata gmx_unused* oriresdata,
                 int gmx_unused*          global_atom_index)
{
    const real three = 3.0;
    const real two   = 2.0;
    real       kb, b0, kcub;
    real       dr, dr2, dist, kdist, kdist2, fbond, vbond, vtot;
    rvec       dx;
    int        i, ki, type, ai, aj;

    vtot = 0.0;
    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];

        b0   = forceparams[type].cubic.b0;
        kb   = forceparams[type].cubic.kb;
        kcub = forceparams[type].cubic.kcub;

        ki  = pbc_rvec_sub(pbc, x[ai], x[aj], dx); /*   3          */
        dr2 = iprod(dx, dx);                       /*   5          */

        if (dr2 == 0.0)
        {
            continue;
        }

        dr     = dr2 * gmx::invsqrt(dr2); /*  10          */
        dist   = dr - b0;
        kdist  = kb * dist;
        kdist2 = kdist * dist;

        vbond = kdist2 + kcub * kdist2 * dist;
        fbond = -(two * kdist + three * kdist2 * kcub) / dr;

        vtot += vbond; /* 21 */

        spreadBondForces<flavor>(fbond, dx, ai, aj, f, ki, fshift); /* 15 */
    } /*  54 TOTAL    */
    return vtot;
}

template<BondedKernelFlavor flavor>
std::enable_if_t<flavor != BondedKernelFlavor::ForcesSimdWhenAvailable || !GMX_SIMD_HAVE_REAL, real>
bond_class2(int              nbonds,
            const t_iatom    forceatoms[],
            const t_iparams  forceparams[],
            const rvec       x[],
            rvec4            f[],
            rvec             fshift[],
            const t_pbc*     pbc,
            real gmx_unused  lambda,
            real gmx_unused* dvdlambda,
            gmx::ArrayRef<const real> /*charge*/,
            t_fcdata gmx_unused*     fcd,
            t_disresdata gmx_unused* disresdata,
            t_oriresdata gmx_unused* oriresdata,
            int gmx_unused*          global_atom_index)
{
    real vtot = 0;
    rvec dx;
    const bool traceEnabled = pcffClass2TraceEnabled();

    for (int i = 0; i < nbonds;)
    {
        const int type = forceatoms[i++];
        const int ai   = forceatoms[i++];
        const int aj   = forceatoms[i++];

        const auto& params = forceparams[type].bond_class2;

        const int  ki  = pcffClass2RvecSub(pbc, x[ai], x[aj], dx);
        const real rsq = iprod(dx, dx);
        const real r   = std::sqrt(rsq);
        const real dr  = r - params.r0;
        const real dr2 = dr * dr;
        const real dr3 = dr2 * dr;
        const real de  = 2 * params.k2 * dr + 3 * params.k3 * dr2 + 4 * params.k4 * dr3;
        const real fbond = (r > 0 ? -de / r : 0);

        if constexpr (computeEnergy(flavor))
        {
            const real dr4 = dr3 * dr;
            vtot += params.k2 * dr2 + params.k3 * dr3 + params.k4 * dr4;
        }

        if (rsq > 0)
        {
            if (traceEnabled)
            {
                const int  traceAtoms[2] = { ai, aj };
                const real traceForces[2][DIM] = { { fbond * dx[XX], fbond * dx[YY], fbond * dx[ZZ] },
                                                   { -fbond * dx[XX], -fbond * dx[YY], -fbond * dx[ZZ] } };
                pcffClass2TraceInteraction(
                        "bond_class2", type, traceAtoms, 2, traceForces, global_atom_index);
            }
            spreadBondForces<flavor>(fbond, dx, ai, aj, f, ki, fshift);
        }
    }

    return vtot;
}

#if GMX_SIMD_HAVE_REAL

template<BondedKernelFlavor flavor>
std::enable_if_t<flavor == BondedKernelFlavor::ForcesSimdWhenAvailable, real>
bond_class2(int              nbonds,
            const t_iatom    forceatoms[],
            const t_iparams  forceparams[],
            const rvec       x[],
            rvec4            f[],
            rvec gmx_unused  fshift[],
            const t_pbc*     pbc,
            real gmx_unused  lambda,
            real gmx_unused* dvdlambda,
            gmx::ArrayRef<const real> charge,
            t_fcdata gmx_unused*     fcd,
            t_disresdata gmx_unused* disresdata,
            t_oriresdata gmx_unused* oriresdata,
            int gmx_unused*          global_atom_index)
{
    if (pcffClass2TraceEnabled())
    {
        return bond_class2<BondedKernelFlavor::ForcesNoSimd>(nbonds,
                                                            forceatoms,
                                                            forceparams,
                                                            x,
                                                            f,
                                                            fshift,
                                                            pbc,
                                                            lambda,
                                                            dvdlambda,
                                                            charge,
                                                            fcd,
                                                            disresdata,
                                                            oriresdata,
                                                            global_atom_index);
    }

    constexpr int                            nfa1 = 3;
    alignas(GMX_SIMD_ALIGNMENT) std::int32_t ai[GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) std::int32_t aj[GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) real         coeff[4 * GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) real         pbc_simd[9 * GMX_SIMD_REAL_WIDTH];

    const bool applyPbc = !pcffClass2RawBondedDeltasRequested();
    if (applyPbc)
    {
        set_pbc_simd(pbc, pbc_simd);
    }

    const SimdReal real_eps(2 * GMX_REAL_EPS);
    const SimdReal two(2.0_real);
    const SimdReal three(3.0_real);
    const SimdReal four(4.0_real);

    for (int i = 0; i < nbonds; i += GMX_SIMD_REAL_WIDTH * nfa1)
    {
        int iu = i;
        for (int s = 0; s < GMX_SIMD_REAL_WIDTH; s++)
        {
            const int type = forceatoms[iu];
            ai[s]          = forceatoms[iu + 1];
            aj[s]          = forceatoms[iu + 2];

            if (i + s * nfa1 < nbonds)
            {
                coeff[s]                           = forceparams[type].bond_class2.k2;
                coeff[GMX_SIMD_REAL_WIDTH + s]     = forceparams[type].bond_class2.k3;
                coeff[2 * GMX_SIMD_REAL_WIDTH + s] = forceparams[type].bond_class2.k4;
                coeff[3 * GMX_SIMD_REAL_WIDTH + s] = forceparams[type].bond_class2.r0;

                if (iu + nfa1 < nbonds)
                {
                    iu += nfa1;
                }
            }
            else
            {
                coeff[s]                           = 0;
                coeff[GMX_SIMD_REAL_WIDTH + s]     = 0;
                coeff[2 * GMX_SIMD_REAL_WIDTH + s] = 0;
                coeff[3 * GMX_SIMD_REAL_WIDTH + s] = 0;
            }
        }

        SimdReal xi, yi, zi;
        SimdReal xj, yj, zj;
        gatherLoadUTranspose<3>(reinterpret_cast<const real*>(x), ai, &xi, &yi, &zi);
        gatherLoadUTranspose<3>(reinterpret_cast<const real*>(x), aj, &xj, &yj, &zj);
        SimdReal dx = xi - xj;
        SimdReal dy = yi - yj;
        SimdReal dz = zi - zj;

        if (applyPbc)
        {
            pbc_correct_dx_simd(&dx, &dy, &dz, pbc_simd);
        }

        const SimdReal dist2      = dx * dx + dy * dy + dz * dz;
        const SimdReal invDist    = invsqrt(max(dist2, real_eps));
        // Correct the rounded reciprocal-square-root product before subtracting
        // r0: stiff Class2 bonds amplify a one-ulp error in the bond length.
        const SimdReal approximateDist = dist2 * invDist;
        const SimdReal dist = fma(fma(-approximateDist, approximateDist, dist2),
                                  SimdReal(0.5_real) * invDist, approximateDist);
        const SimdReal dr         = dist - load<SimdReal>(coeff + 3 * GMX_SIMD_REAL_WIDTH);
        const SimdReal dr2        = dr * dr;
        const SimdReal dr3        = dr2 * dr;
        const SimdReal de         = two * load<SimdReal>(coeff) * dr
                            + three * load<SimdReal>(coeff + GMX_SIMD_REAL_WIDTH) * dr2
                            + four * load<SimdReal>(coeff + 2 * GMX_SIMD_REAL_WIDTH) * dr3;
        const SimdReal forceOverR = -de * invDist;

        const SimdReal fx = forceOverR * dx;
        const SimdReal fy = forceOverR * dy;
        const SimdReal fz = forceOverR * dz;

        transposeScatterIncrU<4>(reinterpret_cast<real*>(f), ai, fx, fy, fz);
        transposeScatterDecrU<4>(reinterpret_cast<real*>(f), aj, fx, fy, fz);
    }

    return 0;
}

#endif // GMX_SIMD_HAVE_REAL

template<BondedKernelFlavor flavor>
real FENE_bonds(int              nbonds,
                const t_iatom    forceatoms[],
                const t_iparams  forceparams[],
                const rvec       x[],
                rvec4            f[],
                rvec             fshift[],
                const t_pbc*     pbc,
                real gmx_unused  lambda,
                real gmx_unused* dvdlambda,
                gmx::ArrayRef<const real> /*charge*/,
                t_fcdata gmx_unused*     fcd,
                t_disresdata gmx_unused* disresdata,
                t_oriresdata gmx_unused* oriresdata,
                int*                     global_atom_index)
{
    const real half = 0.5;
    const real one  = 1.0;
    real       bm, kb;
    real       dr2, bm2, omdr2obm2, fbond, vbond, vtot;
    rvec       dx;
    int        i, ki, type, ai, aj;

    vtot = 0.0;
    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];

        bm = forceparams[type].fene.bm;
        kb = forceparams[type].fene.kb;

        ki  = pbc_rvec_sub(pbc, x[ai], x[aj], dx); /*   3          */
        dr2 = iprod(dx, dx);                       /*   5          */

        if (dr2 == 0.0)
        {
            continue;
        }

        bm2 = bm * bm;

        if (dr2 >= bm2)
        {
            gmx_fatal(FARGS,
                      "r^2 (%f) >= bm^2 (%f) in FENE bond between atoms %d and %d",
                      dr2,
                      bm2,
                      glatnr(global_atom_index, ai),
                      glatnr(global_atom_index, aj));
        }

        omdr2obm2 = one - dr2 / bm2;

        vbond = -half * kb * bm2 * std::log(omdr2obm2);
        fbond = -kb / omdr2obm2;

        vtot += vbond; /* 35 */

        spreadBondForces<flavor>(fbond, dx, ai, aj, f, ki, fshift); /* 15 */
    } /*  58 TOTAL    */
    return vtot;
}

real harmonic(real kA, real kB, real xA, real xB, real x, real lambda, real* V, real* F)
{
    const real half = 0.5;
    real       L1, kk, x0, dx, dx2;
    real       v, f, dvdlambda;

    L1 = 1.0 - lambda;
    kk = L1 * kA + lambda * kB;
    x0 = L1 * xA + lambda * xB;

    dx  = x - x0;
    dx2 = dx * dx;

    f         = -kk * dx;
    v         = half * kk * dx2;
    dvdlambda = half * (kB - kA) * dx2 + (xA - xB) * kk * dx;

    *F = f;
    *V = v;

    return dvdlambda;

    /* That was 19 flops */
}

template<BondedKernelFlavor flavor>
std::enable_if_t<flavor != BondedKernelFlavor::ForcesSimdWhenAvailable || !GMX_SIMD_HAVE_REAL, real>
bonds(int             nbonds,
      const t_iatom   forceatoms[],
      const t_iparams forceparams[],
      const rvec      x[],
      rvec4           f[],
      rvec            fshift[],
      const t_pbc*    pbc,
      real            lambda,
      real*           dvdlambda,
      gmx::ArrayRef<const real> /*charge*/,
      t_fcdata gmx_unused*     fcd,
      t_disresdata gmx_unused* disresdata,
      t_oriresdata gmx_unused* oriresdata,
      int gmx_unused*          global_atom_index)
{
    int  i, ki, ai, aj, type;
    real dr, dr2, fbond, vbond, vtot;
    rvec dx;

    vtot = 0.0;
    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];

        ki  = pbc_rvec_sub(pbc, x[ai], x[aj], dx); /*   3      */
        dr2 = iprod(dx, dx);                       /*   5		*/
        dr  = std::sqrt(dr2);                      /*  10		*/

        *dvdlambda += harmonic(forceparams[type].harmonic.krA,
                               forceparams[type].harmonic.krB,
                               forceparams[type].harmonic.rA,
                               forceparams[type].harmonic.rB,
                               dr,
                               lambda,
                               &vbond,
                               &fbond); /*  19  */

        if (dr2 == 0.0)
        {
            continue;
        }


        vtot += vbond;              /* 1*/
        fbond *= gmx::invsqrt(dr2); /*   6		*/

        spreadBondForces<flavor>(fbond, dx, ai, aj, f, ki, fshift); /* 15 */
    } /* 59 TOTAL	*/
    return vtot;
}

#if GMX_SIMD_HAVE_REAL

/*! \brief Computes forces (only) for harmonic bonds using SIMD intrinsics
 *
 * As plain-C bonds(), but using SIMD to calculate many bonds at once.
 * This routines does not calculate energies and shift forces.
 */
template<BondedKernelFlavor flavor>
std::enable_if_t<flavor == BondedKernelFlavor::ForcesSimdWhenAvailable, real>
bonds(int              nbonds,
      const t_iatom    forceatoms[],
      const t_iparams  forceparams[],
      const rvec       x[],
      rvec4            f[],
      rvec gmx_unused  fshift[],
      const t_pbc*     pbc,
      real gmx_unused  lambda,
      real gmx_unused* dvdlambda,
      gmx::ArrayRef<const real> /*charge*/,
      t_fcdata gmx_unused*     fcd,
      t_disresdata gmx_unused* disresdata,
      t_oriresdata gmx_unused* oriresdata,
      int gmx_unused*          global_atom_index)
{
    constexpr int                            nfa1 = 3;
    alignas(GMX_SIMD_ALIGNMENT) std::int32_t ai[GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) std::int32_t aj[GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) real         coeff[2 * GMX_SIMD_REAL_WIDTH];

    alignas(GMX_SIMD_ALIGNMENT) real pbc_simd[9 * GMX_SIMD_REAL_WIDTH];

    set_pbc_simd(pbc, pbc_simd);

    const SimdReal real_eps = SimdReal(GMX_REAL_EPS);

    /* nbonds is the number of bonds times nfa1, here we step GMX_SIMD_REAL_WIDTH angles */
    for (int i = 0; i < nbonds; i += GMX_SIMD_REAL_WIDTH * nfa1)
    {
        /* Collect atoms for GMX_SIMD_REAL_WIDTH angles.
         * iu indexes into forceatoms, we should not let iu go beyond nbonds.
         */
        int iu = i;
        for (int s = 0; s < GMX_SIMD_REAL_WIDTH; s++)
        {
            const int type = forceatoms[iu];
            ai[s]          = forceatoms[iu + 1];
            aj[s]          = forceatoms[iu + 2];

            /* At the end fill the arrays with the last atoms and 0 params */
            if (i + s * nfa1 < nbonds)
            {
                coeff[s]                       = forceparams[type].harmonic.krA;
                coeff[GMX_SIMD_REAL_WIDTH + s] = forceparams[type].harmonic.rA;

                if (iu + nfa1 < nbonds)
                {
                    iu += nfa1;
                }
            }
            else
            {
                coeff[s]                       = 0;
                coeff[GMX_SIMD_REAL_WIDTH + s] = 0;
            }
        }

        /* Store the non PBC corrected distances packed and aligned */
        SimdReal xi, yi, zi;
        SimdReal xj, yj, zj;
        gatherLoadUTranspose<3>(reinterpret_cast<const real*>(x), ai, &xi, &yi, &zi);
        gatherLoadUTranspose<3>(reinterpret_cast<const real*>(x), aj, &xj, &yj, &zj);
        SimdReal rij_x = xi - xj;
        SimdReal rij_y = yi - yj;
        SimdReal rij_z = zi - zj;

        pbc_correct_dx_simd(&rij_x, &rij_y, &rij_z, pbc_simd);

        const SimdReal dist2 = rij_x * rij_x + rij_y * rij_y + rij_z * rij_z;
        // Here we avoid sqrt(0), the force will be zero because rij=0
        const SimdReal invDist = invsqrt(max(dist2, real_eps));

        const SimdReal k  = load<SimdReal>(coeff);
        const SimdReal r0 = load<SimdReal>(coeff + GMX_SIMD_REAL_WIDTH);

        // Compute the force divided by the distance
        const SimdReal forceOverR = -k * (dist2 * invDist - r0) * invDist;

        const SimdReal f_x = forceOverR * rij_x;
        const SimdReal f_y = forceOverR * rij_y;
        const SimdReal f_z = forceOverR * rij_z;

        transposeScatterIncrU<4>(reinterpret_cast<real*>(f), ai, f_x, f_y, f_z);
        transposeScatterDecrU<4>(reinterpret_cast<real*>(f), aj, f_x, f_y, f_z);
    }

    return 0;
}

#endif // GMX_SIMD_HAVE_REAL

template<BondedKernelFlavor flavor>
real restraint_bonds(int             nbonds,
                     const t_iatom   forceatoms[],
                     const t_iparams forceparams[],
                     const rvec      x[],
                     rvec4           f[],
                     rvec            fshift[],
                     const t_pbc*    pbc,
                     real            lambda,
                     real*           dvdlambda,
                     gmx::ArrayRef<const real> /*charge*/,
                     t_fcdata gmx_unused*     fcd,
                     t_disresdata gmx_unused* disresdata,
                     t_oriresdata gmx_unused* oriresdata,
                     int gmx_unused*          global_atom_index)
{
    int  i, ki, ai, aj, type;
    real dr, dr2, fbond, vbond, vtot;
    real L1;
    real low, dlow, up1, dup1, up2, dup2, k, dk;
    real drh, drh2;
    rvec dx;

    L1 = 1.0 - lambda;

    vtot = 0.0;
    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];

        ki  = pbc_rvec_sub(pbc, x[ai], x[aj], dx); /*   3      */
        dr2 = iprod(dx, dx);                       /*   5		*/
        dr  = dr2 * gmx::invsqrt(dr2);             /*  10		*/

        low  = L1 * forceparams[type].restraint.lowA + lambda * forceparams[type].restraint.lowB;
        dlow = -forceparams[type].restraint.lowA + forceparams[type].restraint.lowB;
        up1  = L1 * forceparams[type].restraint.up1A + lambda * forceparams[type].restraint.up1B;
        dup1 = -forceparams[type].restraint.up1A + forceparams[type].restraint.up1B;
        up2  = L1 * forceparams[type].restraint.up2A + lambda * forceparams[type].restraint.up2B;
        dup2 = -forceparams[type].restraint.up2A + forceparams[type].restraint.up2B;
        k    = L1 * forceparams[type].restraint.kA + lambda * forceparams[type].restraint.kB;
        dk   = -forceparams[type].restraint.kA + forceparams[type].restraint.kB;
        /* 24 */

        if (dr < low)
        {
            drh   = dr - low;
            drh2  = drh * drh;
            vbond = 0.5 * k * drh2;
            fbond = -k * drh;
            *dvdlambda += 0.5 * dk * drh2 - k * dlow * drh;
        } /* 11 */
        else if (dr <= up1)
        {
            vbond = 0;
            fbond = 0;
        }
        else if (dr <= up2)
        {
            drh   = dr - up1;
            drh2  = drh * drh;
            vbond = 0.5 * k * drh2;
            fbond = -k * drh;
            *dvdlambda += 0.5 * dk * drh2 - k * dup1 * drh;
        } /* 11	*/
        else
        {
            drh   = dr - up2;
            vbond = k * (up2 - up1) * (0.5 * (up2 - up1) + drh);
            fbond = -k * (up2 - up1);
            *dvdlambda += dk * (up2 - up1) * (0.5 * (up2 - up1) + drh)
                          + k * (dup2 - dup1) * (up2 - up1 + drh) - k * (up2 - up1) * dup2;
        }

        if (dr2 == 0.0)
        {
            continue;
        }

        vtot += vbond;              /* 1*/
        fbond *= gmx::invsqrt(dr2); /*   6		*/

        spreadBondForces<flavor>(fbond, dx, ai, aj, f, ki, fshift); /* 15 */
    } /* 59 TOTAL	*/

    return vtot;
}

template<BondedKernelFlavor flavor>
real polarize(int                       nbonds,
              const t_iatom             forceatoms[],
              const t_iparams           forceparams[],
              const rvec                x[],
              rvec4                     f[],
              rvec                      fshift[],
              const t_pbc*              pbc,
              real                      lambda,
              real*                     dvdlambda,
              gmx::ArrayRef<const real> charge,
              t_fcdata gmx_unused*      fcd,
              t_disresdata gmx_unused*  disresdata,
              t_oriresdata gmx_unused*  oriresdata,
              int gmx_unused*           global_atom_index)
{
    int  i, ki, ai, aj, type;
    real dr, dr2, fbond, vbond, vtot, ksh;
    rvec dx;

    vtot = 0.0;
    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];
        ksh  = gmx::square(charge[aj]) * gmx::c_one4PiEps0 / forceparams[type].polarize.alpha;

        ki  = pbc_rvec_sub(pbc, x[ai], x[aj], dx); /*   3      */
        dr2 = iprod(dx, dx);                       /*   5		*/
        dr  = std::sqrt(dr2);                      /*  10		*/

        *dvdlambda += harmonic(ksh, ksh, 0, 0, dr, lambda, &vbond, &fbond); /*  19  */

        if (dr2 == 0.0)
        {
            continue;
        }

        vtot += vbond;              /* 1*/
        fbond *= gmx::invsqrt(dr2); /*   6		*/

        spreadBondForces<flavor>(fbond, dx, ai, aj, f, ki, fshift); /* 15 */
    } /* 59 TOTAL	*/
    return vtot;
}

template<BondedKernelFlavor flavor>
real anharm_polarize(int                       nbonds,
                     const t_iatom             forceatoms[],
                     const t_iparams           forceparams[],
                     const rvec                x[],
                     rvec4                     f[],
                     rvec                      fshift[],
                     const t_pbc*              pbc,
                     real                      lambda,
                     real*                     dvdlambda,
                     gmx::ArrayRef<const real> charge,
                     t_fcdata gmx_unused*      fcd,
                     t_disresdata gmx_unused*  disresdata,
                     t_oriresdata gmx_unused*  oriresdata,
                     int gmx_unused*           global_atom_index)
{
    int  i, ki, ai, aj, type;
    real dr, dr2, fbond, vbond, vtot, ksh, khyp, drcut, ddr, ddr3;
    rvec dx;

    vtot = 0.0;
    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];
        ksh = gmx::square(charge[aj]) * gmx::c_one4PiEps0 / forceparams[type].anharm_polarize.alpha; /* 7*/
        khyp  = forceparams[type].anharm_polarize.khyp;
        drcut = forceparams[type].anharm_polarize.drcut;

        ki  = pbc_rvec_sub(pbc, x[ai], x[aj], dx); /*   3      */
        dr2 = iprod(dx, dx);                       /*   5		*/
        dr  = dr2 * gmx::invsqrt(dr2);             /*  10		*/

        *dvdlambda += harmonic(ksh, ksh, 0, 0, dr, lambda, &vbond, &fbond); /*  19  */

        if (dr2 == 0.0)
        {
            continue;
        }

        if (dr > drcut)
        {
            ddr  = dr - drcut;
            ddr3 = ddr * ddr * ddr;
            vbond += khyp * ddr * ddr3;
            fbond -= 4 * khyp * ddr3;
        }
        fbond *= gmx::invsqrt(dr2); /*   6		*/
        vtot += vbond;              /* 1*/

        spreadBondForces<flavor>(fbond, dx, ai, aj, f, ki, fshift); /* 15 */
    } /* 72 TOTAL	*/
    return vtot;
}

template<BondedKernelFlavor flavor>
real water_pol(int                       nbonds,
               const t_iatom             forceatoms[],
               const t_iparams           forceparams[],
               const rvec                x[],
               rvec4                     f[],
               rvec gmx_unused           fshift[],
               const t_pbc gmx_unused*   pbc,
               real gmx_unused           lambda,
               real gmx_unused*          dvdlambda,
               gmx::ArrayRef<const real> charge,
               t_fcdata gmx_unused*      fcd,
               t_disresdata gmx_unused*  disresdata,
               t_oriresdata gmx_unused*  oriresdata,
               int gmx_unused*           global_atom_index)
{
    /* This routine implements anisotropic polarizibility for water, through
     * a shell connected to a dummy with spring constant that differ in the
     * three spatial dimensions in the molecular frame.
     */
    int  i, m, aO, aH1, aH2, aD, aS, type, type0, ki;
    rvec dOH1, dOH2, dHH, dOD, dDS, nW, kk, dx, kdx, proj;
    real vtot, fij, r_HH, r_OD, r_nW, tx, ty, tz, qS;

    vtot = 0.0;
    if (nbonds > 0)
    {
        type0  = forceatoms[0];
        aS     = forceatoms[5];
        qS     = charge[aS];
        kk[XX] = gmx::square(qS) * gmx::c_one4PiEps0 / forceparams[type0].wpol.al_x;
        kk[YY] = gmx::square(qS) * gmx::c_one4PiEps0 / forceparams[type0].wpol.al_y;
        kk[ZZ] = gmx::square(qS) * gmx::c_one4PiEps0 / forceparams[type0].wpol.al_z;
        r_HH   = 1.0 / forceparams[type0].wpol.rHH;
        for (i = 0; (i < nbonds); i += 6)
        {
            type = forceatoms[i];
            if (type != type0)
            {
                gmx_fatal(FARGS, "Sorry, type = %d, type0 = %d, file = %s, line = %d", type, type0, __FILE__, __LINE__);
            }
            aO  = forceatoms[i + 1];
            aH1 = forceatoms[i + 2];
            aH2 = forceatoms[i + 3];
            aD  = forceatoms[i + 4];
            aS  = forceatoms[i + 5];

            /* Compute vectors describing the water frame */
            pbc_rvec_sub(pbc, x[aH1], x[aO], dOH1);
            pbc_rvec_sub(pbc, x[aH2], x[aO], dOH2);
            pbc_rvec_sub(pbc, x[aH2], x[aH1], dHH);
            pbc_rvec_sub(pbc, x[aD], x[aO], dOD);
            ki = pbc_rvec_sub(pbc, x[aS], x[aD], dDS);
            cprod(dOH1, dOH2, nW);

            /* Compute inverse length of normal vector
             * (this one could be precomputed, but I'm too lazy now)
             */
            r_nW = gmx::invsqrt(iprod(nW, nW));
            /* This is for precision, but does not make a big difference,
             * it can go later.
             */
            r_OD = gmx::invsqrt(iprod(dOD, dOD));

            /* Normalize the vectors in the water frame */
            svmul(r_nW, nW, nW);
            svmul(r_HH, dHH, dHH);
            svmul(r_OD, dOD, dOD);

            /* Compute displacement of shell along components of the vector */
            dx[ZZ] = iprod(dDS, dOD);
            /* Compute projection on the XY plane: dDS - dx[ZZ]*dOD */
            for (m = 0; (m < DIM); m++)
            {
                proj[m] = dDS[m] - dx[ZZ] * dOD[m];
            }

            /*dx[XX] = iprod(dDS,nW);
               dx[YY] = iprod(dDS,dHH);*/
            dx[XX] = iprod(proj, nW);
            for (m = 0; (m < DIM); m++)
            {
                proj[m] -= dx[XX] * nW[m];
            }
            dx[YY] = iprod(proj, dHH);
            /* Now compute the forces and energy */
            kdx[XX] = kk[XX] * dx[XX];
            kdx[YY] = kk[YY] * dx[YY];
            kdx[ZZ] = kk[ZZ] * dx[ZZ];
            vtot += iprod(dx, kdx);

            for (m = 0; (m < DIM); m++)
            {
                /* This is a tensor operation but written out for speed */
                tx  = nW[m] * kdx[XX];
                ty  = dHH[m] * kdx[YY];
                tz  = dOD[m] * kdx[ZZ];
                fij = -tx - ty - tz;
                f[aS][m] += fij;
                f[aD][m] -= fij;
                if constexpr (computeVirial(flavor))
                {
                    fshift[ki][m] += fij;
                    fshift[c_centralShiftIndex][m] -= fij;
                }
            }
        }
    }
    return 0.5 * vtot;
}

template<BondedKernelFlavor flavor>
real do_1_thole(const rvec xi, const rvec xj, rvec fi, rvec fj, const t_pbc* pbc, real qq, rvec fshift[], real afac)
{
    rvec r12;
    real r12sq, r12_1, r12bar, v0, v1, fscal, ebar, fff;
    int  m, t;

    t = pbc_rvec_sub(pbc, xi, xj, r12); /*  3 */

    r12sq  = iprod(r12, r12);                                                     /*  5 */
    r12_1  = gmx::invsqrt(r12sq);                                                 /*  5 */
    r12bar = afac / r12_1;                                                        /*  5 */
    v0     = qq * gmx::c_one4PiEps0 * r12_1;                                      /*  2 */
    ebar   = std::exp(-r12bar);                                                   /*  5 */
    v1     = (1 - (1 + 0.5 * r12bar) * ebar);                                     /*  4 */
    fscal  = ((v0 * r12_1) * v1 - v0 * 0.5 * afac * ebar * (r12bar + 1)) * r12_1; /* 9 */

    for (m = 0; (m < DIM); m++)
    {
        fff = fscal * r12[m];
        fi[m] += fff;
        fj[m] -= fff;
        if constexpr (computeVirial(flavor))
        {
            fshift[t][m] += fff;
            fshift[c_centralShiftIndex][m] -= fff;
        }
    } /* 15 */

    return v0 * v1; /* 1 */
    /* 54 */
}

template<BondedKernelFlavor flavor>
real thole_pol(int                       nbonds,
               const t_iatom             forceatoms[],
               const t_iparams           forceparams[],
               const rvec                x[],
               rvec4                     f[],
               rvec                      fshift[],
               const t_pbc*              pbc,
               real gmx_unused           lambda,
               real gmx_unused*          dvdlambda,
               gmx::ArrayRef<const real> charge,
               t_fcdata gmx_unused*      fcd,
               t_disresdata gmx_unused*  disresdata,
               t_oriresdata gmx_unused*  oriresdata,
               int gmx_unused*           global_atom_index)
{
    /* Interaction between two pairs of particles with opposite charge */
    int  i, type, a1, da1, a2, da2;
    real q1, q2, qq, a, al1, al2, afac;
    real V = 0;

    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        a1   = forceatoms[i++];
        da1  = forceatoms[i++];
        a2   = forceatoms[i++];
        da2  = forceatoms[i++];
        q1   = charge[da1];
        q2   = charge[da2];
        a    = forceparams[type].thole.a;
        al1  = forceparams[type].thole.alpha1;
        al2  = forceparams[type].thole.alpha2;
        qq   = q1 * q2;
        afac = a * gmx::invsixthroot(al1 * al2);
        V += do_1_thole<flavor>(x[a1], x[a2], f[a1], f[a2], pbc, qq, fshift, afac);
        V += do_1_thole<flavor>(x[da1], x[a2], f[da1], f[a2], pbc, -qq, fshift, afac);
        V += do_1_thole<flavor>(x[a1], x[da2], f[a1], f[da2], pbc, -qq, fshift, afac);
        V += do_1_thole<flavor>(x[da1], x[da2], f[da1], f[da2], pbc, qq, fshift, afac);
    }
    /* 290 flops */
    return V;
}

template<BondedKernelFlavor flavor>
std::enable_if_t<flavor != BondedKernelFlavor::ForcesSimdWhenAvailable || !GMX_SIMD_HAVE_REAL, real>
angles(int             nbonds,
       const t_iatom   forceatoms[],
       const t_iparams forceparams[],
       const rvec      x[],
       rvec4           f[],
       rvec            fshift[],
       const t_pbc*    pbc,
       real            lambda,
       real*           dvdlambda,
       gmx::ArrayRef<const real> /*charge*/,
       t_fcdata gmx_unused*     fcd,
       t_disresdata gmx_unused* disresdata,
       t_oriresdata gmx_unused* oriresdata,
       int gmx_unused*          global_atom_index)
{
    int  i, ai, aj, ak, t1, t2, type;
    rvec r_ij, r_kj;
    real cos_theta, cos_theta2, theta, dVdt, va, vtot;

    vtot = 0.0;
    for (i = 0; i < nbonds;)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];
        ak   = forceatoms[i++];

        theta = bond_angle(x[ai], x[aj], x[ak], pbc, r_ij, r_kj, &cos_theta, &t1, &t2); /*  41 */

        *dvdlambda += harmonic(forceparams[type].harmonic.krA,
                               forceparams[type].harmonic.krB,
                               forceparams[type].harmonic.rA * gmx::c_deg2Rad,
                               forceparams[type].harmonic.rB * gmx::c_deg2Rad,
                               theta,
                               lambda,
                               &va,
                               &dVdt); /*  21  */
        vtot += va;

        cos_theta2 = gmx::square(cos_theta);
        if (cos_theta2 < 1)
        {
            int  m;
            real st, sth;
            real cik, cii, ckk;
            real nrkj2, nrij2;
            real nrkj_1, nrij_1;
            rvec f_i, f_j, f_k;

            st    = dVdt * gmx::invsqrt(1 - cos_theta2); /*  12		*/
            sth   = st * cos_theta;                      /*   1		*/
            nrij2 = iprod(r_ij, r_ij);                   /*   5		*/
            nrkj2 = iprod(r_kj, r_kj);                   /*   5		*/

            nrij_1 = gmx::invsqrt(nrij2); /*  10		*/
            nrkj_1 = gmx::invsqrt(nrkj2); /*  10		*/

            cik = st * nrij_1 * nrkj_1;  /*   2		*/
            cii = sth * nrij_1 * nrij_1; /*   2		*/
            ckk = sth * nrkj_1 * nrkj_1; /*   2		*/

            for (m = 0; m < DIM; m++)
            { /*  39		*/
                f_i[m] = -(cik * r_kj[m] - cii * r_ij[m]);
                f_k[m] = -(cik * r_ij[m] - ckk * r_kj[m]);
                f_j[m] = -f_i[m] - f_k[m];
                f[ai][m] += f_i[m];
                f[aj][m] += f_j[m];
                f[ak][m] += f_k[m];
            }
            if constexpr (computeVirial(flavor))
            {
                rvec_inc(fshift[t1], f_i);
                rvec_inc(fshift[c_centralShiftIndex], f_j);
                rvec_inc(fshift[t2], f_k);
            }
        } /* 161 TOTAL	*/
    }

    return vtot;
}

#if GMX_SIMD_HAVE_REAL

/* As angles, but using SIMD to calculate many angles at once.
 * This routines does not calculate energies and shift forces.
 */
template<BondedKernelFlavor flavor>
std::enable_if_t<flavor == BondedKernelFlavor::ForcesSimdWhenAvailable, real>
angles(int              nbonds,
       const t_iatom    forceatoms[],
       const t_iparams  forceparams[],
       const rvec       x[],
       rvec4            f[],
       rvec gmx_unused  fshift[],
       const t_pbc*     pbc,
       real gmx_unused  lambda,
       real gmx_unused* dvdlambda,
       gmx::ArrayRef<const real> /*charge*/,
       t_fcdata gmx_unused*     fcd,
       t_disresdata gmx_unused* disresdata,
       t_oriresdata gmx_unused* oriresdata,
       int gmx_unused*          global_atom_index)
{
    const int                                nfa1 = 4;
    int                                      i, iu, s;
    int                                      type;
    alignas(GMX_SIMD_ALIGNMENT) std::int32_t ai[GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) std::int32_t aj[GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) std::int32_t ak[GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) real         coeff[2 * GMX_SIMD_REAL_WIDTH];
    SimdReal                                 deg2rad_S(gmx::c_deg2Rad);
    SimdReal                                 xi_S, yi_S, zi_S;
    SimdReal                                 xj_S, yj_S, zj_S;
    SimdReal                                 xk_S, yk_S, zk_S;
    SimdReal                                 k_S, theta0_S;
    SimdReal                                 rijx_S, rijy_S, rijz_S;
    SimdReal                                 rkjx_S, rkjy_S, rkjz_S;
    SimdReal                                 one_S(1.0);
    SimdReal one_min_eps_S(1.0_real - GMX_REAL_EPS); // Largest number < 1

    SimdReal                         rij_rkj_S;
    SimdReal                         nrij2_S, nrij_1_S;
    SimdReal                         nrkj2_S, nrkj_1_S;
    SimdReal                         cos_S, invsin_S;
    SimdReal                         cos2_S;
    SimdReal                         theta_S;
    SimdReal                         st_S, sth_S;
    SimdReal                         cik_S, cii_S, ckk_S;
    SimdReal                         f_ix_S, f_iy_S, f_iz_S;
    SimdReal                         f_kx_S, f_ky_S, f_kz_S;
    alignas(GMX_SIMD_ALIGNMENT) real pbc_simd[9 * GMX_SIMD_REAL_WIDTH];

    set_pbc_simd(pbc, pbc_simd);

    /* nbonds is the number of angles times nfa1, here we step GMX_SIMD_REAL_WIDTH angles */
    for (i = 0; (i < nbonds); i += GMX_SIMD_REAL_WIDTH * nfa1)
    {
        /* Collect atoms for GMX_SIMD_REAL_WIDTH angles.
         * iu indexes into forceatoms, we should not let iu go beyond nbonds.
         */
        iu = i;
        for (s = 0; s < GMX_SIMD_REAL_WIDTH; s++)
        {
            type  = forceatoms[iu];
            ai[s] = forceatoms[iu + 1];
            aj[s] = forceatoms[iu + 2];
            ak[s] = forceatoms[iu + 3];

            /* At the end fill the arrays with the last atoms and 0 params */
            if (i + s * nfa1 < nbonds)
            {
                coeff[s]                       = forceparams[type].harmonic.krA;
                coeff[GMX_SIMD_REAL_WIDTH + s] = forceparams[type].harmonic.rA;

                if (iu + nfa1 < nbonds)
                {
                    iu += nfa1;
                }
            }
            else
            {
                coeff[s]                       = 0;
                coeff[GMX_SIMD_REAL_WIDTH + s] = 0;
            }
        }

        /* Store the non PBC corrected distances packed and aligned */
        gatherLoadUTranspose<3>(reinterpret_cast<const real*>(x), ai, &xi_S, &yi_S, &zi_S);
        gatherLoadUTranspose<3>(reinterpret_cast<const real*>(x), aj, &xj_S, &yj_S, &zj_S);
        gatherLoadUTranspose<3>(reinterpret_cast<const real*>(x), ak, &xk_S, &yk_S, &zk_S);
        rijx_S = xi_S - xj_S;
        rijy_S = yi_S - yj_S;
        rijz_S = zi_S - zj_S;
        rkjx_S = xk_S - xj_S;
        rkjy_S = yk_S - yj_S;
        rkjz_S = zk_S - zj_S;

        k_S      = load<SimdReal>(coeff);
        theta0_S = load<SimdReal>(coeff + GMX_SIMD_REAL_WIDTH) * deg2rad_S;

        pbc_correct_dx_simd(&rijx_S, &rijy_S, &rijz_S, pbc_simd);
        pbc_correct_dx_simd(&rkjx_S, &rkjy_S, &rkjz_S, pbc_simd);

        rij_rkj_S = iprod(rijx_S, rijy_S, rijz_S, rkjx_S, rkjy_S, rkjz_S);

        nrij2_S = norm2(rijx_S, rijy_S, rijz_S);
        nrkj2_S = norm2(rkjx_S, rkjy_S, rkjz_S);

        nrij_1_S = invsqrt(nrij2_S);
        nrkj_1_S = invsqrt(nrkj2_S);

        cos_S = rij_rkj_S * nrij_1_S * nrkj_1_S;

        /* We compute cos^2 using a division instead of squaring cos_S,
         * as we would then get additional error contributions from
         * the two invsqrt operations, which get amplified by
         * the 1/sqrt(1-cos^2) for cos values close to 1.
         *
         * Note that the non-SIMD version of angles() avoids this issue
         * by computing the cosine using double precision.
         */
        cos2_S = rij_rkj_S * rij_rkj_S / (nrij2_S * nrkj2_S);

        /* To allow for 0 and 180 degrees, we need to avoid issues when
         * the cosine is close to -1 and 1. For acos() the argument needs
         * to be in that range. For cos^2 we take the min of cos^2 and 1 - 1bit,
         * so we can safely compute 1/sin as 1/sqrt(1 - cos^2).
         */
        cos_S  = max(cos_S, -one_S);
        cos_S  = min(cos_S, one_S);
        cos2_S = min(cos2_S, one_min_eps_S);

        theta_S = acos(cos_S);

        invsin_S = invsqrt(one_S - cos2_S);

        st_S  = k_S * (theta0_S - theta_S) * invsin_S;
        sth_S = st_S * cos_S;

        cik_S = st_S * nrij_1_S * nrkj_1_S;
        cii_S = sth_S * nrij_1_S * nrij_1_S;
        ckk_S = sth_S * nrkj_1_S * nrkj_1_S;

        f_ix_S = cii_S * rijx_S;
        f_ix_S = fnma(cik_S, rkjx_S, f_ix_S);
        f_iy_S = cii_S * rijy_S;
        f_iy_S = fnma(cik_S, rkjy_S, f_iy_S);
        f_iz_S = cii_S * rijz_S;
        f_iz_S = fnma(cik_S, rkjz_S, f_iz_S);
        f_kx_S = ckk_S * rkjx_S;
        f_kx_S = fnma(cik_S, rijx_S, f_kx_S);
        f_ky_S = ckk_S * rkjy_S;
        f_ky_S = fnma(cik_S, rijy_S, f_ky_S);
        f_kz_S = ckk_S * rkjz_S;
        f_kz_S = fnma(cik_S, rijz_S, f_kz_S);

        transposeScatterIncrU<4>(reinterpret_cast<real*>(f), ai, f_ix_S, f_iy_S, f_iz_S);
        transposeScatterDecrU<4>(
                reinterpret_cast<real*>(f), aj, f_ix_S + f_kx_S, f_iy_S + f_ky_S, f_iz_S + f_kz_S);
        transposeScatterIncrU<4>(reinterpret_cast<real*>(f), ak, f_kx_S, f_ky_S, f_kz_S);
    }

    return 0;
}

#endif // GMX_SIMD_HAVE_REAL

template<BondedKernelFlavor flavor>
real linear_angles(int             nbonds,
                   const t_iatom   forceatoms[],
                   const t_iparams forceparams[],
                   const rvec      x[],
                   rvec4           f[],
                   rvec            fshift[],
                   const t_pbc*    pbc,
                   real            lambda,
                   real*           dvdlambda,
                   gmx::ArrayRef<const real> /*charge*/,
                   t_fcdata gmx_unused*     fcd,
                   t_disresdata gmx_unused* disresdata,
                   t_oriresdata gmx_unused* oriresdata,
                   int gmx_unused*          global_atom_index)
{
    int  i, m, ai, aj, ak, t1, t2, type;
    rvec f_i, f_j, f_k;
    real L1, kA, kB, aA, aB, dr, dr2, va, vtot, a, b, klin;
    rvec r_ij, r_kj, r_ik, dx;

    L1   = 1 - lambda;
    vtot = 0.0;
    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];
        ak   = forceatoms[i++];

        kA   = forceparams[type].linangle.klinA;
        kB   = forceparams[type].linangle.klinB;
        klin = L1 * kA + lambda * kB;

        aA = forceparams[type].linangle.aA;
        aB = forceparams[type].linangle.aB;
        a  = L1 * aA + lambda * aB;
        b  = 1 - a;

        t1 = pbc_rvec_sub(pbc, x[ai], x[aj], r_ij);
        t2 = pbc_rvec_sub(pbc, x[ak], x[aj], r_kj);
        rvec_sub(r_ij, r_kj, r_ik);

        dr2 = 0;
        for (m = 0; (m < DIM); m++)
        {
            dr = -a * r_ij[m] - b * r_kj[m];
            dr2 += dr * dr;
            dx[m]  = dr;
            f_i[m] = a * klin * dr;
            f_k[m] = b * klin * dr;
            f_j[m] = -(f_i[m] + f_k[m]);
            f[ai][m] += f_i[m];
            f[aj][m] += f_j[m];
            f[ak][m] += f_k[m];
        }
        va = 0.5 * klin * dr2;
        *dvdlambda += 0.5 * (kB - kA) * dr2 + klin * (aB - aA) * iprod(dx, r_ik);

        vtot += va;

        if constexpr (computeVirial(flavor))
        {
            rvec_inc(fshift[t1], f_i);
            rvec_inc(fshift[c_centralShiftIndex], f_j);
            rvec_inc(fshift[t2], f_k);
        }
    } /* 57 TOTAL	*/
    return vtot;
}

template<BondedKernelFlavor flavor>
std::enable_if_t<flavor != BondedKernelFlavor::ForcesSimdWhenAvailable || !GMX_SIMD_HAVE_REAL, real>
urey_bradley(int             nbonds,
             const t_iatom   forceatoms[],
             const t_iparams forceparams[],
             const rvec      x[],
             rvec4           f[],
             rvec            fshift[],
             const t_pbc*    pbc,
             real            lambda,
             real*           dvdlambda,
             gmx::ArrayRef<const real> /*charge*/,
             t_fcdata gmx_unused*     fcd,
             t_disresdata gmx_unused* disresdata,
             t_oriresdata gmx_unused* oriresdata,
             int gmx_unused*          global_atom_index)
{
    int  i, m, ai, aj, ak, t1, t2, type, ki;
    rvec r_ij, r_kj, r_ik;
    real cos_theta, cos_theta2, theta;
    real dVdt, va, vtot, dr, dr2, vbond, fbond, fik;
    real kthA, th0A, kUBA, r13A, kthB, th0B, kUBB, r13B;

    vtot = 0.0;
    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];
        ak   = forceatoms[i++];
        th0A = forceparams[type].u_b.thetaA * gmx::c_deg2Rad;
        kthA = forceparams[type].u_b.kthetaA;
        r13A = forceparams[type].u_b.r13A;
        kUBA = forceparams[type].u_b.kUBA;
        th0B = forceparams[type].u_b.thetaB * gmx::c_deg2Rad;
        kthB = forceparams[type].u_b.kthetaB;
        r13B = forceparams[type].u_b.r13B;
        kUBB = forceparams[type].u_b.kUBB;

        theta = bond_angle(x[ai], x[aj], x[ak], pbc, r_ij, r_kj, &cos_theta, &t1, &t2); /*  41 */

        *dvdlambda += harmonic(kthA, kthB, th0A, th0B, theta, lambda, &va, &dVdt); /*  21  */
        vtot += va;

        ki  = pbc_rvec_sub(pbc, x[ai], x[ak], r_ik); /*   3      */
        dr2 = iprod(r_ik, r_ik);                     /*   5		*/
        dr  = dr2 * gmx::invsqrt(dr2);               /*  10		*/

        *dvdlambda += harmonic(kUBA, kUBB, r13A, r13B, dr, lambda, &vbond, &fbond); /*  19  */

        cos_theta2 = gmx::square(cos_theta); /*   1		*/
        if (cos_theta2 < 1)
        {
            real st, sth;
            real cik, cii, ckk;
            real nrkj2, nrij2;
            rvec f_i, f_j, f_k;

            st    = dVdt * gmx::invsqrt(1 - cos_theta2); /*  12		*/
            sth   = st * cos_theta;                      /*   1		*/
            nrkj2 = iprod(r_kj, r_kj);                   /*   5		*/
            nrij2 = iprod(r_ij, r_ij);

            cik = st * gmx::invsqrt(nrkj2 * nrij2); /*  12		*/
            cii = sth / nrij2;                      /*  10		*/
            ckk = sth / nrkj2;                      /*  10		*/

            for (m = 0; (m < DIM); m++) /*  39		*/
            {
                f_i[m] = -(cik * r_kj[m] - cii * r_ij[m]);
                f_k[m] = -(cik * r_ij[m] - ckk * r_kj[m]);
                f_j[m] = -f_i[m] - f_k[m];
                f[ai][m] += f_i[m];
                f[aj][m] += f_j[m];
                f[ak][m] += f_k[m];
            }
            if constexpr (computeVirial(flavor))
            {
                rvec_inc(fshift[t1], f_i);
                rvec_inc(fshift[c_centralShiftIndex], f_j);
                rvec_inc(fshift[t2], f_k);
            }
        } /* 161 TOTAL	*/
        /* Time for the bond calculations */
        if (dr2 == 0.0)
        {
            continue;
        }

        vtot += vbond;              /* 1*/
        fbond *= gmx::invsqrt(dr2); /*   6		*/

        for (m = 0; (m < DIM); m++) /*  15		*/
        {
            fik = fbond * r_ik[m];
            f[ai][m] += fik;
            f[ak][m] -= fik;
            if constexpr (computeVirial(flavor))
            {
                fshift[ki][m] += fik;
                fshift[c_centralShiftIndex][m] -= fik;
            }
        }
    }
    return vtot;
}

#if GMX_SIMD_HAVE_REAL

/* As urey_bradley, but using SIMD to calculate many potentials at once.
 * This routines does not calculate energies and shift forces.
 */
template<BondedKernelFlavor flavor>
std::enable_if_t<flavor == BondedKernelFlavor::ForcesSimdWhenAvailable, real>
urey_bradley(int              nbonds,
             const t_iatom    forceatoms[],
             const t_iparams  forceparams[],
             const rvec       x[],
             rvec4            f[],
             rvec gmx_unused  fshift[],
             const t_pbc*     pbc,
             real gmx_unused  lambda,
             real gmx_unused* dvdlambda,
             gmx::ArrayRef<const real> /*charge*/,
             t_fcdata gmx_unused*     fcd,
             t_disresdata gmx_unused* disresdata,
             t_oriresdata gmx_unused* oriresdata,
             int gmx_unused*          global_atom_index)
{
    constexpr int                            nfa1 = 4;
    alignas(GMX_SIMD_ALIGNMENT) std::int32_t ai[GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) std::int32_t aj[GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) std::int32_t ak[GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) real         coeff[4 * GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) real         pbc_simd[9 * GMX_SIMD_REAL_WIDTH];

    set_pbc_simd(pbc, pbc_simd);

    /* nbonds is the number of angles times nfa1, here we step GMX_SIMD_REAL_WIDTH angles */
    for (int i = 0; i < nbonds; i += GMX_SIMD_REAL_WIDTH * nfa1)
    {
        /* Collect atoms for GMX_SIMD_REAL_WIDTH angles.
         * iu indexes into forceatoms, we should not let iu go beyond nbonds.
         */
        int iu = i;
        for (int s = 0; s < GMX_SIMD_REAL_WIDTH; s++)
        {
            const int type = forceatoms[iu];
            ai[s]          = forceatoms[iu + 1];
            aj[s]          = forceatoms[iu + 2];
            ak[s]          = forceatoms[iu + 3];

            /* At the end fill the arrays with the last atoms and 0 params */
            if (i + s * nfa1 < nbonds)
            {
                coeff[s]                           = forceparams[type].u_b.kthetaA;
                coeff[GMX_SIMD_REAL_WIDTH + s]     = forceparams[type].u_b.thetaA;
                coeff[GMX_SIMD_REAL_WIDTH * 2 + s] = forceparams[type].u_b.kUBA;
                coeff[GMX_SIMD_REAL_WIDTH * 3 + s] = forceparams[type].u_b.r13A;

                if (iu + nfa1 < nbonds)
                {
                    iu += nfa1;
                }
            }
            else
            {
                coeff[s]                           = 0;
                coeff[GMX_SIMD_REAL_WIDTH + s]     = 0;
                coeff[GMX_SIMD_REAL_WIDTH * 2 + s] = 0;
                coeff[GMX_SIMD_REAL_WIDTH * 3 + s] = 0;
            }
        }

        SimdReal xi_S, yi_S, zi_S;
        SimdReal xj_S, yj_S, zj_S;
        SimdReal xk_S, yk_S, zk_S;

        /* Store the non PBC corrected distances packed and aligned */
        gatherLoadUTranspose<3>(reinterpret_cast<const real*>(x), ai, &xi_S, &yi_S, &zi_S);
        gatherLoadUTranspose<3>(reinterpret_cast<const real*>(x), aj, &xj_S, &yj_S, &zj_S);
        gatherLoadUTranspose<3>(reinterpret_cast<const real*>(x), ak, &xk_S, &yk_S, &zk_S);
        SimdReal rijx_S = xi_S - xj_S;
        SimdReal rijy_S = yi_S - yj_S;
        SimdReal rijz_S = zi_S - zj_S;
        SimdReal rkjx_S = xk_S - xj_S;
        SimdReal rkjy_S = yk_S - yj_S;
        SimdReal rkjz_S = zk_S - zj_S;
        SimdReal rikx_S = xi_S - xk_S;
        SimdReal riky_S = yi_S - yk_S;
        SimdReal rikz_S = zi_S - zk_S;

        const SimdReal ktheta_S = load<SimdReal>(coeff);
        const SimdReal theta0_S = load<SimdReal>(coeff + GMX_SIMD_REAL_WIDTH) * gmx::c_deg2Rad;
        const SimdReal kUB_S    = load<SimdReal>(coeff + 2 * GMX_SIMD_REAL_WIDTH);
        const SimdReal r13_S    = load<SimdReal>(coeff + 3 * GMX_SIMD_REAL_WIDTH);

        pbc_correct_dx_simd(&rijx_S, &rijy_S, &rijz_S, pbc_simd);
        pbc_correct_dx_simd(&rkjx_S, &rkjy_S, &rkjz_S, pbc_simd);
        pbc_correct_dx_simd(&rikx_S, &riky_S, &rikz_S, pbc_simd);

        const SimdReal rij_rkj_S = iprod(rijx_S, rijy_S, rijz_S, rkjx_S, rkjy_S, rkjz_S);

        const SimdReal dr2_S = iprod(rikx_S, riky_S, rikz_S, rikx_S, riky_S, rikz_S);

        const SimdReal nrij2_S = norm2(rijx_S, rijy_S, rijz_S);
        const SimdReal nrkj2_S = norm2(rkjx_S, rkjy_S, rkjz_S);

        const SimdReal nrij_1_S = invsqrt(nrij2_S);
        const SimdReal nrkj_1_S = invsqrt(nrkj2_S);
        const SimdReal invdr2_S = invsqrt(dr2_S);
        const SimdReal dr_S     = dr2_S * invdr2_S;

        constexpr real min_one_plus_eps = -1.0 + 2.0 * GMX_REAL_EPS; // Smallest number > -1

        /* To allow for 180 degrees, we take the max of cos and -1 + 1bit,
         * so we can safely get the 1/sin from 1/sqrt(1 - cos^2).
         * This also ensures that rounding errors would cause the argument
         * of simdAcos to be < -1.
         * Note that we do not take precautions for cos(0)=1, so the bonds
         * in an angle should not align at an angle of 0 degrees.
         */
        const SimdReal cos_S = max(rij_rkj_S * nrij_1_S * nrkj_1_S, min_one_plus_eps);

        const SimdReal theta_S  = acos(cos_S);
        const SimdReal invsin_S = invsqrt(1.0 - cos_S * cos_S);
        const SimdReal st_S     = ktheta_S * (theta0_S - theta_S) * invsin_S;
        const SimdReal sth_S    = st_S * cos_S;

        const SimdReal cik_S = st_S * nrij_1_S * nrkj_1_S;
        const SimdReal cii_S = sth_S * nrij_1_S * nrij_1_S;
        const SimdReal ckk_S = sth_S * nrkj_1_S * nrkj_1_S;

        const SimdReal sUB_S = kUB_S * (r13_S - dr_S) * invdr2_S;

        const SimdReal f_ikx_S = sUB_S * rikx_S;
        const SimdReal f_iky_S = sUB_S * riky_S;
        const SimdReal f_ikz_S = sUB_S * rikz_S;

        const SimdReal f_ix_S = fnma(cik_S, rkjx_S, cii_S * rijx_S) + f_ikx_S;
        const SimdReal f_iy_S = fnma(cik_S, rkjy_S, cii_S * rijy_S) + f_iky_S;
        const SimdReal f_iz_S = fnma(cik_S, rkjz_S, cii_S * rijz_S) + f_ikz_S;
        const SimdReal f_kx_S = fnma(cik_S, rijx_S, ckk_S * rkjx_S) - f_ikx_S;
        const SimdReal f_ky_S = fnma(cik_S, rijy_S, ckk_S * rkjy_S) - f_iky_S;
        const SimdReal f_kz_S = fnma(cik_S, rijz_S, ckk_S * rkjz_S) - f_ikz_S;

        transposeScatterIncrU<4>(reinterpret_cast<real*>(f), ai, f_ix_S, f_iy_S, f_iz_S);
        transposeScatterDecrU<4>(
                reinterpret_cast<real*>(f), aj, f_ix_S + f_kx_S, f_iy_S + f_ky_S, f_iz_S + f_kz_S);
        transposeScatterIncrU<4>(reinterpret_cast<real*>(f), ak, f_kx_S, f_ky_S, f_kz_S);
    }

    return 0;
}

#endif // GMX_SIMD_HAVE_REAL

template<BondedKernelFlavor flavor>
real quartic_angles(int              nbonds,
                    const t_iatom    forceatoms[],
                    const t_iparams  forceparams[],
                    const rvec       x[],
                    rvec4            f[],
                    rvec             fshift[],
                    const t_pbc*     pbc,
                    real gmx_unused  lambda,
                    real gmx_unused* dvdlambda,
                    gmx::ArrayRef<const real> /*charge*/,
                    t_fcdata gmx_unused*     fcd,
                    t_disresdata gmx_unused* disresdata,
                    t_oriresdata gmx_unused* oriresdata,
                    int gmx_unused*          global_atom_index)
{
    int  i, j, ai, aj, ak, t1, t2, type;
    rvec r_ij, r_kj;
    real cos_theta, cos_theta2, theta, dt, dVdt, va, dtp, c, vtot;

    vtot = 0.0;
    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];
        ak   = forceatoms[i++];

        theta = bond_angle(x[ai], x[aj], x[ak], pbc, r_ij, r_kj, &cos_theta, &t1, &t2); /*  41 */

        dt = theta - forceparams[type].qangle.theta * gmx::c_deg2Rad; /* 2          */

        dVdt = 0;
        va   = forceparams[type].qangle.c[0];
        dtp  = 1.0;
        for (j = 1; j <= 4; j++)
        {
            c = forceparams[type].qangle.c[j];
            dVdt -= j * c * dtp;
            dtp *= dt;
            va += c * dtp;
        }
        /* 20 */

        vtot += va;

        cos_theta2 = gmx::square(cos_theta); /*   1		*/
        if (cos_theta2 < 1)
        {
            int  m;
            real st, sth;
            real cik, cii, ckk;
            real nrkj2, nrij2;
            rvec f_i, f_j, f_k;

            st    = dVdt * gmx::invsqrt(1 - cos_theta2); /*  12		*/
            sth   = st * cos_theta;                      /*   1		*/
            nrkj2 = iprod(r_kj, r_kj);                   /*   5		*/
            nrij2 = iprod(r_ij, r_ij);

            cik = st * gmx::invsqrt(nrkj2 * nrij2); /*  12		*/
            cii = sth / nrij2;                      /*  10		*/
            ckk = sth / nrkj2;                      /*  10		*/

            for (m = 0; (m < DIM); m++) /*  39		*/
            {
                f_i[m] = -(cik * r_kj[m] - cii * r_ij[m]);
                f_k[m] = -(cik * r_ij[m] - ckk * r_kj[m]);
                f_j[m] = -f_i[m] - f_k[m];
                f[ai][m] += f_i[m];
                f[aj][m] += f_j[m];
                f[ak][m] += f_k[m];
            }

            if constexpr (computeVirial(flavor))
            {
                rvec_inc(fshift[t1], f_i);
                rvec_inc(fshift[c_centralShiftIndex], f_j);
                rvec_inc(fshift[t2], f_k);
            }
        } /* 153 TOTAL	*/
    }
    return vtot;
}

template<BondedKernelFlavor flavor>
std::enable_if_t<flavor != BondedKernelFlavor::ForcesSimdWhenAvailable || !GMX_SIMD_HAVE_REAL, real>
angle_class2(int              nbonds,
             const t_iatom    forceatoms[],
             const t_iparams  forceparams[],
             const rvec       x[],
             rvec4            f[],
             rvec             fshift[],
             const t_pbc*     pbc,
             real gmx_unused  lambda,
             real gmx_unused* dvdlambda,
             gmx::ArrayRef<const real> /*charge*/,
             t_fcdata gmx_unused*     fcd,
             t_disresdata gmx_unused* disresdata,
             t_oriresdata gmx_unused* oriresdata,
             int gmx_unused*          global_atom_index)
{
    constexpr real c_small = 0.001_real;

    real vtot = 0;
    rvec del1, del2;
    const bool traceEnabled = pcffClass2TraceEnabled();

    for (int i = 0; i < nbonds;)
    {
        const int type = forceatoms[i++];
        const int ai   = forceatoms[i++];
        const int aj   = forceatoms[i++];
        const int ak   = forceatoms[i++];

        const auto& params = forceparams[type].angle_class2;

        const int t1 = pcffClass2RvecSub(pbc, x[ai], x[aj], del1);
        const int t2 = pcffClass2RvecSub(pbc, x[ak], x[aj], del2);

        const real rsq1 = iprod(del1, del1);
        const real rsq2 = iprod(del2, del2);
        const real r1   = std::sqrt(rsq1);
        const real r2   = std::sqrt(rsq2);
        const real r12  = r1 * r2;
        const real invR1   = 1 / r1;
        const real invR2   = 1 / r2;
        const real invR12  = 1 / r12;
        const real invRsq1 = 1 / rsq1;
        const real invRsq2 = 1 / rsq2;

        real c = iprod(del1, del2) * invR12;
        c      = std::clamp(c, -1.0_real, 1.0_real);

        real s = std::sqrt(1 - c * c);
        if (s < c_small)
        {
            s = c_small;
        }
        s = 1 / s;

        const real dtheta  = std::acos(c) - params.theta0;
        const real dtheta2 = dtheta * dtheta;
        const real dtheta3 = dtheta2 * dtheta;

        const real deAngle = 2 * params.k2 * dtheta + 3 * params.k3 * dtheta2
                             + 4 * params.k4 * dtheta3;
        const real a   = -deAngle * s;
        const real a11 = a * c * invRsq1;
        const real a12 = -a * invR12;
        const real a22 = a * c * invRsq2;

        rvec f_i = { a11 * del1[XX] + a12 * del2[XX],
                     a11 * del1[YY] + a12 * del2[YY],
                     a11 * del1[ZZ] + a12 * del2[ZZ] };
        rvec f_k = { a22 * del2[XX] + a12 * del1[XX],
                     a22 * del2[YY] + a12 * del1[YY],
                     a22 * del2[ZZ] + a12 * del1[ZZ] };

        if constexpr (computeEnergy(flavor))
        {
            const real dtheta4 = dtheta3 * dtheta;
            vtot += params.k2 * dtheta2 + params.k3 * dtheta3 + params.k4 * dtheta4;
        }

        real dr1 = r1 - params.bb_r1;
        real dr2 = r2 - params.bb_r2;
        const real tk1 = params.bb_k * dr1;
        const real tk2 = params.bb_k * dr2;

        f_i[XX] -= del1[XX] * tk2 * invR1;
        f_i[YY] -= del1[YY] * tk2 * invR1;
        f_i[ZZ] -= del1[ZZ] * tk2 * invR1;
        f_k[XX] -= del2[XX] * tk1 * invR2;
        f_k[YY] -= del2[YY] * tk1 * invR2;
        f_k[ZZ] -= del2[ZZ] * tk1 * invR2;

        if constexpr (computeEnergy(flavor))
        {
            vtot += params.bb_k * dr1 * dr2;
        }

        dr1 = r1 - params.ba_r1;
        dr2 = r2 - params.ba_r2;

        const real aa1 = s * dr1 * params.ba_k1;
        const real aa2 = s * dr2 * params.ba_k2;

        real aa11 = aa1 * c * invRsq1;
        real aa12 = -aa1 * invR12;
        real aa21 = aa2 * c * invRsq1;
        real aa22 = -aa2 * invR12;

        const rvec v1 = { aa11 * del1[XX] + aa12 * del2[XX],
                          aa11 * del1[YY] + aa12 * del2[YY],
                          aa11 * del1[ZZ] + aa12 * del2[ZZ] };
        const rvec v2 = { aa21 * del1[XX] + aa22 * del2[XX],
                          aa21 * del1[YY] + aa22 * del2[YY],
                          aa21 * del1[ZZ] + aa22 * del2[ZZ] };

        aa11 = aa1 * c * invRsq2;
        aa21 = aa2 * c * invRsq2;

        const rvec v3 = { aa11 * del2[XX] + aa12 * del1[XX],
                          aa11 * del2[YY] + aa12 * del1[YY],
                          aa11 * del2[ZZ] + aa12 * del1[ZZ] };
        const rvec v4 = { aa21 * del2[XX] + aa22 * del1[XX],
                          aa21 * del2[YY] + aa22 * del1[YY],
                          aa21 * del2[ZZ] + aa22 * del1[ZZ] };

        const real b1 = params.ba_k1 * dtheta * invR1;
        const real b2 = params.ba_k2 * dtheta * invR2;

        f_i[XX] -= v1[XX] + b1 * del1[XX] + v2[XX];
        f_i[YY] -= v1[YY] + b1 * del1[YY] + v2[YY];
        f_i[ZZ] -= v1[ZZ] + b1 * del1[ZZ] + v2[ZZ];
        f_k[XX] -= v3[XX] + b2 * del2[XX] + v4[XX];
        f_k[YY] -= v3[YY] + b2 * del2[YY] + v4[YY];
        f_k[ZZ] -= v3[ZZ] + b2 * del2[ZZ] + v4[ZZ];

        if constexpr (computeEnergy(flavor))
        {
            vtot += params.ba_k1 * dr1 * dtheta + params.ba_k2 * dr2 * dtheta;
        }

        rvec f_j;
        for (int m = 0; m < DIM; m++)
        {
            f_j[m] = -f_i[m] - f_k[m];
        }

        if (traceEnabled)
        {
            const int  traceAtoms[3] = { ai, aj, ak };
            const real traceForces[3][DIM] = { { f_i[XX], f_i[YY], f_i[ZZ] },
                                               { f_j[XX], f_j[YY], f_j[ZZ] },
                                               { f_k[XX], f_k[YY], f_k[ZZ] } };
            pcffClass2TraceInteraction(
                    "angle_class2", type, traceAtoms, 3, traceForces, global_atom_index);
        }

        for (int m = 0; m < DIM; m++)
        {
            f[ai][m] += f_i[m];
            f[aj][m] += f_j[m];
            f[ak][m] += f_k[m];
        }

        if constexpr (computeVirial(flavor))
        {
            rvec_inc(fshift[t1], f_i);
            rvec_inc(fshift[c_centralShiftIndex], f_j);
            rvec_inc(fshift[t2], f_k);
        }
    }

    return vtot;
}

#if GMX_SIMD_HAVE_REAL

template<BondedKernelFlavor flavor>
std::enable_if_t<flavor == BondedKernelFlavor::ForcesSimdWhenAvailable, real>
angle_class2(int              nbonds,
             const t_iatom    forceatoms[],
             const t_iparams  forceparams[],
             const rvec       x[],
             rvec4            f[],
             rvec gmx_unused  fshift[],
             const t_pbc*     pbc,
             real gmx_unused  lambda,
             real gmx_unused* dvdlambda,
             gmx::ArrayRef<const real> charge,
             t_fcdata gmx_unused*     fcd,
             t_disresdata gmx_unused* disresdata,
             t_oriresdata gmx_unused* oriresdata,
             int gmx_unused*          global_atom_index)
{
    if (pcffClass2TraceEnabled())
    {
        return angle_class2<BondedKernelFlavor::ForcesNoSimd>(nbonds,
                                                             forceatoms,
                                                             forceparams,
                                                             x,
                                                             f,
                                                             fshift,
                                                             pbc,
                                                             lambda,
                                                             dvdlambda,
                                                             charge,
                                                             fcd,
                                                             disresdata,
                                                             oriresdata,
                                                             global_atom_index);
    }

    constexpr int nfa1 = 4;
    constexpr int c_numParams = 11;
    constexpr int c_k2Offset = 0;
    constexpr int c_k3Offset = 1;
    constexpr int c_k4Offset = 2;
    constexpr int c_theta0Offset = 3;
    constexpr int c_bbKOffset = 4;
    constexpr int c_bbR1Offset = 5;
    constexpr int c_bbR2Offset = 6;
    constexpr int c_baK1Offset = 7;
    constexpr int c_baK2Offset = 8;
    constexpr int c_baR1Offset = 9;
    constexpr int c_baR2Offset = 10;

    alignas(GMX_SIMD_ALIGNMENT) std::int32_t ai[GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) std::int32_t aj[GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) std::int32_t ak[GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) real         coeff[c_numParams * GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) real         pbc_simd[9 * GMX_SIMD_REAL_WIDTH];

    const bool applyPbc = !pcffClass2RawBondedDeltasRequested();
    if (applyPbc)
    {
        set_pbc_simd(pbc, pbc_simd);
    }

    const SimdReal one(1.0_real);
    const SimdReal minusOne(-1.0_real);
    const SimdReal two(2.0_real);
    const SimdReal three(3.0_real);
    const SimdReal four(4.0_real);
    const SimdReal smallSquared(0.001_real * 0.001_real);

    for (int i = 0; i < nbonds; i += GMX_SIMD_REAL_WIDTH * nfa1)
    {
        int iu = i;
        for (int s = 0; s < GMX_SIMD_REAL_WIDTH; s++)
        {
            const int type = forceatoms[iu];
            ai[s]          = forceatoms[iu + 1];
            aj[s]          = forceatoms[iu + 2];
            ak[s]          = forceatoms[iu + 3];

            if (i + s * nfa1 < nbonds)
            {
                coeff[c_k2Offset * GMX_SIMD_REAL_WIDTH + s]     = forceparams[type].angle_class2.k2;
                coeff[c_k3Offset * GMX_SIMD_REAL_WIDTH + s]     = forceparams[type].angle_class2.k3;
                coeff[c_k4Offset * GMX_SIMD_REAL_WIDTH + s]     = forceparams[type].angle_class2.k4;
                coeff[c_theta0Offset * GMX_SIMD_REAL_WIDTH + s] = forceparams[type].angle_class2.theta0;
                coeff[c_bbKOffset * GMX_SIMD_REAL_WIDTH + s]    = forceparams[type].angle_class2.bb_k;
                coeff[c_bbR1Offset * GMX_SIMD_REAL_WIDTH + s]   = forceparams[type].angle_class2.bb_r1;
                coeff[c_bbR2Offset * GMX_SIMD_REAL_WIDTH + s]   = forceparams[type].angle_class2.bb_r2;
                coeff[c_baK1Offset * GMX_SIMD_REAL_WIDTH + s]   = forceparams[type].angle_class2.ba_k1;
                coeff[c_baK2Offset * GMX_SIMD_REAL_WIDTH + s]   = forceparams[type].angle_class2.ba_k2;
                coeff[c_baR1Offset * GMX_SIMD_REAL_WIDTH + s]   = forceparams[type].angle_class2.ba_r1;
                coeff[c_baR2Offset * GMX_SIMD_REAL_WIDTH + s]   = forceparams[type].angle_class2.ba_r2;

                if (iu + nfa1 < nbonds)
                {
                    iu += nfa1;
                }
            }
            else
            {
                for (int param = 0; param < c_numParams; param++)
                {
                    coeff[param * GMX_SIMD_REAL_WIDTH + s] = 0;
                }
            }
        }

        SimdReal xi, yi, zi;
        SimdReal xj, yj, zj;
        SimdReal xk, yk, zk;
        gatherLoadUTranspose<3>(reinterpret_cast<const real*>(x), ai, &xi, &yi, &zi);
        gatherLoadUTranspose<3>(reinterpret_cast<const real*>(x), aj, &xj, &yj, &zj);
        gatherLoadUTranspose<3>(reinterpret_cast<const real*>(x), ak, &xk, &yk, &zk);

        SimdReal del1x = xi - xj;
        SimdReal del1y = yi - yj;
        SimdReal del1z = zi - zj;
        SimdReal del2x = xk - xj;
        SimdReal del2y = yk - yj;
        SimdReal del2z = zk - zj;

        if (applyPbc)
        {
            pbc_correct_dx_simd(&del1x, &del1y, &del1z, pbc_simd);
            pbc_correct_dx_simd(&del2x, &del2y, &del2z, pbc_simd);
        }

        const SimdReal rsq1    = norm2(del1x, del1y, del1z);
        const SimdReal rsq2    = norm2(del2x, del2y, del2z);
        const SimdReal invR1   = invsqrt(rsq1);
        const SimdReal invR2   = invsqrt(rsq2);
        const SimdReal invR12  = invR1 * invR2;
        const SimdReal invRsq1 = invR1 * invR1;
        const SimdReal invRsq2 = invR2 * invR2;
        const SimdReal r1      = rsq1 * invR1;
        const SimdReal r2      = rsq2 * invR2;

        SimdReal c = iprod(del1x, del1y, del1z, del2x, del2y, del2z) * invR12;
        c          = min(max(c, minusOne), one);
        const SimdReal invSinTheta = invsqrt(max(one - c * c, smallSquared));
        const SimdReal dtheta =
                acos(c) - load<SimdReal>(coeff + c_theta0Offset * GMX_SIMD_REAL_WIDTH);
        const SimdReal dtheta2 = dtheta * dtheta;
        const SimdReal dtheta3 = dtheta2 * dtheta;

        const SimdReal deAngle =
                two * load<SimdReal>(coeff + c_k2Offset * GMX_SIMD_REAL_WIDTH) * dtheta
                + three * load<SimdReal>(coeff + c_k3Offset * GMX_SIMD_REAL_WIDTH) * dtheta2
                + four * load<SimdReal>(coeff + c_k4Offset * GMX_SIMD_REAL_WIDTH) * dtheta3;
        const SimdReal a   = -deAngle * invSinTheta;
        const SimdReal a11 = a * c * invRsq1;
        const SimdReal a12 = -a * invR12;
        const SimdReal a22 = a * c * invRsq2;

        SimdReal fix = a11 * del1x + a12 * del2x;
        SimdReal fiy = a11 * del1y + a12 * del2y;
        SimdReal fiz = a11 * del1z + a12 * del2z;
        SimdReal fkx = a22 * del2x + a12 * del1x;
        SimdReal fky = a22 * del2y + a12 * del1y;
        SimdReal fkz = a22 * del2z + a12 * del1z;

        SimdReal dr1 = r1 - load<SimdReal>(coeff + c_bbR1Offset * GMX_SIMD_REAL_WIDTH);
        SimdReal dr2 = r2 - load<SimdReal>(coeff + c_bbR2Offset * GMX_SIMD_REAL_WIDTH);
        const SimdReal bbK = load<SimdReal>(coeff + c_bbKOffset * GMX_SIMD_REAL_WIDTH);
        const SimdReal tk1 = bbK * dr1;
        const SimdReal tk2 = bbK * dr2;

        fix = fix - del1x * tk2 * invR1;
        fiy = fiy - del1y * tk2 * invR1;
        fiz = fiz - del1z * tk2 * invR1;
        fkx = fkx - del2x * tk1 * invR2;
        fky = fky - del2y * tk1 * invR2;
        fkz = fkz - del2z * tk1 * invR2;

        dr1 = r1 - load<SimdReal>(coeff + c_baR1Offset * GMX_SIMD_REAL_WIDTH);
        dr2 = r2 - load<SimdReal>(coeff + c_baR2Offset * GMX_SIMD_REAL_WIDTH);
        const SimdReal baK1 = load<SimdReal>(coeff + c_baK1Offset * GMX_SIMD_REAL_WIDTH);
        const SimdReal baK2 = load<SimdReal>(coeff + c_baK2Offset * GMX_SIMD_REAL_WIDTH);
        const SimdReal aa1  = invSinTheta * dr1 * baK1;
        const SimdReal aa2  = invSinTheta * dr2 * baK2;

        SimdReal aa11 = aa1 * c * invRsq1;
        const SimdReal aa12 = -aa1 * invR12;
        SimdReal aa21 = aa2 * c * invRsq1;
        const SimdReal aa22 = -aa2 * invR12;

        const SimdReal v1x = aa11 * del1x + aa12 * del2x;
        const SimdReal v1y = aa11 * del1y + aa12 * del2y;
        const SimdReal v1z = aa11 * del1z + aa12 * del2z;
        const SimdReal v2x = aa21 * del1x + aa22 * del2x;
        const SimdReal v2y = aa21 * del1y + aa22 * del2y;
        const SimdReal v2z = aa21 * del1z + aa22 * del2z;

        aa11 = aa1 * c * invRsq2;
        aa21 = aa2 * c * invRsq2;

        const SimdReal v3x = aa11 * del2x + aa12 * del1x;
        const SimdReal v3y = aa11 * del2y + aa12 * del1y;
        const SimdReal v3z = aa11 * del2z + aa12 * del1z;
        const SimdReal v4x = aa21 * del2x + aa22 * del1x;
        const SimdReal v4y = aa21 * del2y + aa22 * del1y;
        const SimdReal v4z = aa21 * del2z + aa22 * del1z;

        const SimdReal b1 = baK1 * dtheta * invR1;
        const SimdReal b2 = baK2 * dtheta * invR2;

        fix = fix - v1x - b1 * del1x - v2x;
        fiy = fiy - v1y - b1 * del1y - v2y;
        fiz = fiz - v1z - b1 * del1z - v2z;
        fkx = fkx - v3x - b2 * del2x - v4x;
        fky = fky - v3y - b2 * del2y - v4y;
        fkz = fkz - v3z - b2 * del2z - v4z;

        transposeScatterIncrU<4>(reinterpret_cast<real*>(f), ai, fix, fiy, fiz);
        transposeScatterDecrU<4>(reinterpret_cast<real*>(f), aj, fix + fkx, fiy + fky, fiz + fkz);
        transposeScatterIncrU<4>(reinterpret_cast<real*>(f), ak, fkx, fky, fkz);
    }

    return 0;
}

#endif // GMX_SIMD_HAVE_REAL


#if GMX_SIMD_HAVE_REAL

/* As dih_angle above, but calculates 4 dihedral angles at once using SIMD,
 * also calculates the pre-factor required for the dihedral force update.
 * Note that bv and buf should be register aligned.
 */
inline void dih_angle_simd(const rvec* x,
                           const int*  ai,
                           const int*  aj,
                           const int*  ak,
                           const int*  al,
                           const real* pbc_simd,
                           SimdReal*   phi_S,
                           SimdReal*   mx_S,
                           SimdReal*   my_S,
                           SimdReal*   mz_S,
                           SimdReal*   nx_S,
                           SimdReal*   ny_S,
                           SimdReal*   nz_S,
                           SimdReal*   nrkj_m2_S,
                           SimdReal*   nrkj_n2_S,
                           SimdReal*   p_S,
                           SimdReal*   q_S)
{
    SimdReal xi_S, yi_S, zi_S;
    SimdReal xj_S, yj_S, zj_S;
    SimdReal xk_S, yk_S, zk_S;
    SimdReal xl_S, yl_S, zl_S;
    SimdReal rijx_S, rijy_S, rijz_S;
    SimdReal rkjx_S, rkjy_S, rkjz_S;
    SimdReal rklx_S, rkly_S, rklz_S;
    SimdReal cx_S, cy_S, cz_S;
    SimdReal cn_S;
    SimdReal s_S;
    SimdReal ipr_S;
    SimdReal iprm_S, iprn_S;
    SimdReal nrkj2_S, nrkj_1_S, nrkj_2_S, nrkj_S;
    SimdReal toler_S;
    SimdReal nrkj2_min_S;
    SimdReal real_eps_S;

    /* Used to avoid division by zero.
     * We take into acount that we multiply the result by real_eps_S.
     */
    nrkj2_min_S = SimdReal(GMX_REAL_MIN / (2 * GMX_REAL_EPS));

    /* The value of the last significant bit (GMX_REAL_EPS is half of that) */
    real_eps_S = SimdReal(2 * GMX_REAL_EPS);

    /* Store the non PBC corrected distances packed and aligned */
    gatherLoadUTranspose<3>(reinterpret_cast<const real*>(x), ai, &xi_S, &yi_S, &zi_S);
    gatherLoadUTranspose<3>(reinterpret_cast<const real*>(x), aj, &xj_S, &yj_S, &zj_S);
    gatherLoadUTranspose<3>(reinterpret_cast<const real*>(x), ak, &xk_S, &yk_S, &zk_S);
    gatherLoadUTranspose<3>(reinterpret_cast<const real*>(x), al, &xl_S, &yl_S, &zl_S);
    rijx_S = xi_S - xj_S;
    rijy_S = yi_S - yj_S;
    rijz_S = zi_S - zj_S;
    rkjx_S = xk_S - xj_S;
    rkjy_S = yk_S - yj_S;
    rkjz_S = zk_S - zj_S;
    rklx_S = xk_S - xl_S;
    rkly_S = yk_S - yl_S;
    rklz_S = zk_S - zl_S;

    pbc_correct_dx_simd(&rijx_S, &rijy_S, &rijz_S, pbc_simd);
    pbc_correct_dx_simd(&rkjx_S, &rkjy_S, &rkjz_S, pbc_simd);
    pbc_correct_dx_simd(&rklx_S, &rkly_S, &rklz_S, pbc_simd);

    cprod(rijx_S, rijy_S, rijz_S, rkjx_S, rkjy_S, rkjz_S, mx_S, my_S, mz_S);

    cprod(rkjx_S, rkjy_S, rkjz_S, rklx_S, rkly_S, rklz_S, nx_S, ny_S, nz_S);

    cprod(*mx_S, *my_S, *mz_S, *nx_S, *ny_S, *nz_S, &cx_S, &cy_S, &cz_S);

    cn_S = sqrt(norm2(cx_S, cy_S, cz_S));

    s_S = iprod(*mx_S, *my_S, *mz_S, *nx_S, *ny_S, *nz_S);

    /* Determine the dihedral angle, the sign might need correction */
    *phi_S = atan2(cn_S, s_S);

    ipr_S = iprod(rijx_S, rijy_S, rijz_S, *nx_S, *ny_S, *nz_S);

    iprm_S = norm2(*mx_S, *my_S, *mz_S);
    iprn_S = norm2(*nx_S, *ny_S, *nz_S);

    nrkj2_S = norm2(rkjx_S, rkjy_S, rkjz_S);

    /* Avoid division by zero. When zero, the result is multiplied by 0
     * anyhow, so the 3 max below do not affect the final result.
     */
    nrkj2_S  = max(nrkj2_S, nrkj2_min_S);
    nrkj_1_S = invsqrt(nrkj2_S);
    nrkj_2_S = nrkj_1_S * nrkj_1_S;
    nrkj_S   = nrkj2_S * nrkj_1_S;

    toler_S = nrkj2_S * real_eps_S;

    /* Here the plain-C code uses a conditional, but we can't do that in SIMD.
     * So we take a max with the tolerance instead. Since we multiply with
     * m or n later, the max does not affect the results.
     */
    iprm_S     = max(iprm_S, toler_S);
    iprn_S     = max(iprn_S, toler_S);
    *nrkj_m2_S = nrkj_S * inv(iprm_S);
    *nrkj_n2_S = nrkj_S * inv(iprn_S);

    /* Set sign of phi_S with the sign of ipr_S; phi_S is currently positive */
    *phi_S = copysign(*phi_S, ipr_S);
    *p_S   = iprod(rijx_S, rijy_S, rijz_S, rkjx_S, rkjy_S, rkjz_S);
    *p_S   = *p_S * nrkj_2_S;

    *q_S = iprod(rklx_S, rkly_S, rklz_S, rkjx_S, rkjy_S, rkjz_S);
    *q_S = *q_S * nrkj_2_S;
}

#endif // GMX_SIMD_HAVE_REAL

} // namespace

template<BondedKernelFlavor flavor>
void do_dih_fup(int          i,
                int          j,
                int          k,
                int          l,
                real         ddphi,
                rvec         r_ij,
                rvec         r_kj,
                rvec         r_kl,
                rvec         m,
                rvec         n,
                rvec4        f[],
                rvec         fshift[],
                const t_pbc* pbc,
                const rvec   x[],
                int          t1,
                int          t2,
                int          t3)
{
    /* 143 FLOPS */
    rvec f_i, f_j, f_k, f_l;
    rvec uvec, vvec, svec, dx_jl;
    real iprm, iprn, nrkj, nrkj2, nrkj_1, nrkj_2;
    real a, b, p, q, toler;

    iprm  = iprod(m, m);       /*  5    */
    iprn  = iprod(n, n);       /*  5	*/
    nrkj2 = iprod(r_kj, r_kj); /*  5	*/
    toler = nrkj2 * GMX_REAL_EPS;
    if ((iprm > toler) && (iprn > toler))
    {
        nrkj_1 = gmx::invsqrt(nrkj2);  /* 10	*/
        nrkj_2 = nrkj_1 * nrkj_1;      /*  1	*/
        nrkj   = nrkj2 * nrkj_1;       /*  1	*/
        a      = -ddphi * nrkj / iprm; /* 11	*/
        svmul(a, m, f_i);              /*  3	*/
        b = ddphi * nrkj / iprn;       /* 11	*/
        svmul(b, n, f_l);              /*  3  */
        p = iprod(r_ij, r_kj);         /*  5	*/
        p *= nrkj_2;                   /*  1	*/
        q = iprod(r_kl, r_kj);         /*  5	*/
        q *= nrkj_2;                   /*  1	*/
        svmul(p, f_i, uvec);           /*  3	*/
        svmul(q, f_l, vvec);           /*  3	*/
        rvec_sub(uvec, vvec, svec);    /*  3	*/
        rvec_sub(f_i, svec, f_j);      /*  3	*/
        rvec_add(f_l, svec, f_k);      /*  3	*/
        rvec_inc(f[i], f_i);           /*  3	*/
        rvec_dec(f[j], f_j);           /*  3	*/
        rvec_dec(f[k], f_k);           /*  3	*/
        rvec_inc(f[l], f_l);           /*  3	*/

        if constexpr (computeVirial(flavor))
        {
            if (pbc)
            {
                t3 = pbc_rvec_sub(pbc, x[l], x[j], dx_jl);
            }
            else
            {
                t3 = c_centralShiftIndex;
            }

            rvec_inc(fshift[t1], f_i);
            rvec_dec(fshift[c_centralShiftIndex], f_j);
            rvec_dec(fshift[t2], f_k);
            rvec_inc(fshift[t3], f_l);
        }
    }
    /* 112 TOTAL    */
}

namespace
{

#if GMX_SIMD_HAVE_REAL
/* As do_dih_fup_noshiftf above, but with SIMD and pre-calculated pre-factors */
inline void gmx_simdcall do_dih_fup_noshiftf_simd(const int* ai,
                                                  const int* aj,
                                                  const int* ak,
                                                  const int* al,
                                                  SimdReal   p,
                                                  SimdReal   q,
                                                  SimdReal   f_i_x,
                                                  SimdReal   f_i_y,
                                                  SimdReal   f_i_z,
                                                  SimdReal   mf_l_x,
                                                  SimdReal   mf_l_y,
                                                  SimdReal   mf_l_z,
                                                  rvec4      f[])
{
    SimdReal sx    = p * f_i_x + q * mf_l_x;
    SimdReal sy    = p * f_i_y + q * mf_l_y;
    SimdReal sz    = p * f_i_z + q * mf_l_z;
    SimdReal f_j_x = f_i_x - sx;
    SimdReal f_j_y = f_i_y - sy;
    SimdReal f_j_z = f_i_z - sz;
    SimdReal f_k_x = mf_l_x - sx;
    SimdReal f_k_y = mf_l_y - sy;
    SimdReal f_k_z = mf_l_z - sz;
    transposeScatterIncrU<4>(reinterpret_cast<real*>(f), ai, f_i_x, f_i_y, f_i_z);
    transposeScatterDecrU<4>(reinterpret_cast<real*>(f), aj, f_j_x, f_j_y, f_j_z);
    transposeScatterIncrU<4>(reinterpret_cast<real*>(f), ak, f_k_x, f_k_y, f_k_z);
    transposeScatterDecrU<4>(reinterpret_cast<real*>(f), al, mf_l_x, mf_l_y, mf_l_z);
}
#endif // GMX_SIMD_HAVE_REAL

/*! \brief Computes and returns the proper dihedral force
 *
 * With the appropriate kernel flavor, also computes and accumulates
 * the energy and dV/dlambda.
 */
template<BondedKernelFlavor flavor>
real dopdihs(real cpA, real cpB, real phiA, real phiB, int mult, real phi, real lambda, real* V, real* dvdlambda)
{
    const real L1   = 1.0 - lambda;
    const real ph0  = (L1 * phiA + lambda * phiB) * gmx::c_deg2Rad;
    const real dph0 = (phiB - phiA) * gmx::c_deg2Rad;
    const real cp   = L1 * cpA + lambda * cpB;

    const real mdphi = mult * phi - ph0;
    const real sdphi = std::sin(mdphi);
    const real ddphi = -cp * mult * sdphi;
    if constexpr (computeEnergy(flavor))
    {
        const real v1 = 1 + std::cos(mdphi);
        *V += cp * v1;

        *dvdlambda += (cpB - cpA) * v1 + cp * dph0 * sdphi;
    }

    return ddphi;
    /* That was 40 flops */
}

/*! \brief Similar to \p dopdihs(), except for a minus sign and a different treatment of mult/phi0 */
real dopdihs_min(real cpA, real cpB, real phiA, real phiB, int mult, real phi, real lambda, real* V, real* F)
{
    real v, dvdlambda, mdphi, v1, sdphi, ddphi;
    real L1   = 1.0 - lambda;
    real ph0  = (L1 * phiA + lambda * phiB) * gmx::c_deg2Rad;
    real dph0 = (phiB - phiA) * gmx::c_deg2Rad;
    real cp   = L1 * cpA + lambda * cpB;

    mdphi = mult * (phi - ph0);
    sdphi = std::sin(mdphi);
    ddphi = cp * mult * sdphi;
    v1    = 1.0 - std::cos(mdphi);
    v     = cp * v1;

    dvdlambda = (cpB - cpA) * v1 + cp * dph0 * sdphi;

    *V = v;
    *F = ddphi;

    return dvdlambda;

    /* That was 40 flops */
}

template<BondedKernelFlavor flavor>
std::enable_if_t<flavor != BondedKernelFlavor::ForcesSimdWhenAvailable || !GMX_SIMD_HAVE_REAL, real>
pdihs(int             nbonds,
      const t_iatom   forceatoms[],
      const t_iparams forceparams[],
      const rvec      x[],
      rvec4           f[],
      rvec            fshift[],
      const t_pbc*    pbc,
      real            lambda,
      real*           dvdlambda,
      gmx::ArrayRef<const real> /*charge*/,
      t_fcdata gmx_unused*     fcd,
      t_disresdata gmx_unused* disresdata,
      t_oriresdata gmx_unused* oriresdata,
      int gmx_unused*          global_atom_index)
{
    int  t1, t2, t3;
    rvec r_ij, r_kj, r_kl, m, n;

    real vtot = 0.0;

    for (int i = 0; i < nbonds;)
    {
        const int ai = forceatoms[i + 1];
        const int aj = forceatoms[i + 2];
        const int ak = forceatoms[i + 3];
        const int al = forceatoms[i + 4];

        const real phi =
                dih_angle(x[ai], x[aj], x[ak], x[al], pbc, r_ij, r_kj, r_kl, m, n, &t1, &t2, &t3); /*  84 */

        /* Loop over dihedrals working on the same atoms,
         * so we avoid recalculating angles and distributing forces.
         */
        real ddphi_tot = 0;
        do
        {
            const int type = forceatoms[i];
            ddphi_tot += dopdihs<flavor>(forceparams[type].pdihs.cpA,
                                         forceparams[type].pdihs.cpB,
                                         forceparams[type].pdihs.phiA,
                                         forceparams[type].pdihs.phiB,
                                         forceparams[type].pdihs.mult,
                                         phi,
                                         lambda,
                                         &vtot,
                                         dvdlambda);

            i += 5;
        } while (i < nbonds && forceatoms[i + 1] == ai && forceatoms[i + 2] == aj
                 && forceatoms[i + 3] == ak && forceatoms[i + 4] == al);

        do_dih_fup<flavor>(
                ai, aj, ak, al, ddphi_tot, r_ij, r_kj, r_kl, m, n, f, fshift, pbc, x, t1, t2, t3); /* 112		*/
    } /* 223 TOTAL  */

    return vtot;
}

#if GMX_SIMD_HAVE_REAL

/* As pdihs above, but using SIMD to calculate multiple dihedrals at once */
template<BondedKernelFlavor flavor>
std::enable_if_t<flavor == BondedKernelFlavor::ForcesSimdWhenAvailable, real>
pdihs(int              nbonds,
      const t_iatom    forceatoms[],
      const t_iparams  forceparams[],
      const rvec       x[],
      rvec4            f[],
      rvec gmx_unused  fshift[],
      const t_pbc*     pbc,
      real gmx_unused  lambda,
      real gmx_unused* dvdlambda,
      gmx::ArrayRef<const real> /*charge*/,
      t_fcdata gmx_unused*     fcd,
      t_disresdata gmx_unused* disresdata,
      t_oriresdata gmx_unused* oriresdata,
      int gmx_unused*          global_atom_index)
{
    const int                                nfa1 = 5;
    int                                      i, iu, s;
    int                                      type;
    alignas(GMX_SIMD_ALIGNMENT) std::int32_t ai[GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) std::int32_t aj[GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) std::int32_t ak[GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) std::int32_t al[GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) real         buf[3 * GMX_SIMD_REAL_WIDTH];
    real *                                   cp, *phi0, *mult;
    SimdReal                                 deg2rad_S(gmx::c_deg2Rad);
    SimdReal                                 p_S, q_S;
    SimdReal                                 phi0_S, phi_S;
    SimdReal                                 mx_S, my_S, mz_S;
    SimdReal                                 nx_S, ny_S, nz_S;
    SimdReal                                 nrkj_m2_S, nrkj_n2_S;
    SimdReal                                 cp_S, mdphi_S, mult_S;
    SimdReal                                 sin_S, cos_S;
    SimdReal                                 mddphi_S;
    SimdReal                                 sf_i_S, msf_l_S;
    alignas(GMX_SIMD_ALIGNMENT) real         pbc_simd[9 * GMX_SIMD_REAL_WIDTH];

    /* Extract aligned pointer for parameters and variables */
    cp   = buf + 0 * GMX_SIMD_REAL_WIDTH;
    phi0 = buf + 1 * GMX_SIMD_REAL_WIDTH;
    mult = buf + 2 * GMX_SIMD_REAL_WIDTH;

    set_pbc_simd(pbc, pbc_simd);

    /* nbonds is the number of dihedrals times nfa1, here we step GMX_SIMD_REAL_WIDTH dihs */
    for (i = 0; (i < nbonds); i += GMX_SIMD_REAL_WIDTH * nfa1)
    {
        /* Collect atoms quadruplets for GMX_SIMD_REAL_WIDTH dihedrals.
         * iu indexes into forceatoms, we should not let iu go beyond nbonds.
         */
        iu = i;
        for (s = 0; s < GMX_SIMD_REAL_WIDTH; s++)
        {
            type  = forceatoms[iu];
            ai[s] = forceatoms[iu + 1];
            aj[s] = forceatoms[iu + 2];
            ak[s] = forceatoms[iu + 3];
            al[s] = forceatoms[iu + 4];

            /* At the end fill the arrays with the last atoms and 0 params */
            if (i + s * nfa1 < nbonds)
            {
                cp[s]   = forceparams[type].pdihs.cpA;
                phi0[s] = forceparams[type].pdihs.phiA;
                mult[s] = forceparams[type].pdihs.mult;

                if (iu + nfa1 < nbonds)
                {
                    iu += nfa1;
                }
            }
            else
            {
                cp[s]   = 0;
                phi0[s] = 0;
                mult[s] = 0;
            }
        }

        /* Calculate GMX_SIMD_REAL_WIDTH dihedral angles at once */
        dih_angle_simd(
                x, ai, aj, ak, al, pbc_simd, &phi_S, &mx_S, &my_S, &mz_S, &nx_S, &ny_S, &nz_S, &nrkj_m2_S, &nrkj_n2_S, &p_S, &q_S);

        cp_S   = load<SimdReal>(cp);
        phi0_S = load<SimdReal>(phi0) * deg2rad_S;
        mult_S = load<SimdReal>(mult);

        mdphi_S = fms(mult_S, phi_S, phi0_S);

        /* Calculate GMX_SIMD_REAL_WIDTH sines at once */
        sincos(mdphi_S, &sin_S, &cos_S);
        mddphi_S = cp_S * mult_S * sin_S;
        sf_i_S   = mddphi_S * nrkj_m2_S;
        msf_l_S  = mddphi_S * nrkj_n2_S;

        /* After this m?_S will contain f[i] */
        mx_S = sf_i_S * mx_S;
        my_S = sf_i_S * my_S;
        mz_S = sf_i_S * mz_S;

        /* After this m?_S will contain -f[l] */
        nx_S = msf_l_S * nx_S;
        ny_S = msf_l_S * ny_S;
        nz_S = msf_l_S * nz_S;

        do_dih_fup_noshiftf_simd(ai, aj, ak, al, p_S, q_S, mx_S, my_S, mz_S, nx_S, ny_S, nz_S, f);
    }

    return 0;
}

/* This is mostly a copy of the SIMD flavor of pdihs above, but with using
 * the RB potential instead of a harmonic potential.
 * This function can replace rbdihs() when no energy and virial are needed.
 */
template<BondedKernelFlavor flavor>
std::enable_if_t<flavor == BondedKernelFlavor::ForcesSimdWhenAvailable, real>
rbdihs(int              nbonds,
       const t_iatom    forceatoms[],
       const t_iparams  forceparams[],
       const rvec       x[],
       rvec4            f[],
       rvec gmx_unused  fshift[],
       const t_pbc*     pbc,
       real gmx_unused  lambda,
       real gmx_unused* dvdlambda,
       gmx::ArrayRef<const real> /*charge*/,
       t_fcdata gmx_unused*     fcd,
       t_disresdata gmx_unused* disresdata,
       t_oriresdata gmx_unused* oriresdata,
       int gmx_unused*          global_atom_index)
{
    const int                                nfa1 = 5;
    int                                      i, iu, s, j;
    int                                      type;
    alignas(GMX_SIMD_ALIGNMENT) std::int32_t ai[GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) std::int32_t aj[GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) std::int32_t ak[GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) std::int32_t al[GMX_SIMD_REAL_WIDTH];
    alignas(GMX_SIMD_ALIGNMENT) real         parm[NR_RBDIHS * GMX_SIMD_REAL_WIDTH];

    SimdReal                         p_S, q_S;
    SimdReal                         phi_S;
    SimdReal                         ddphi_S, cosfac_S;
    SimdReal                         mx_S, my_S, mz_S;
    SimdReal                         nx_S, ny_S, nz_S;
    SimdReal                         nrkj_m2_S, nrkj_n2_S;
    SimdReal                         parm_S, c_S;
    SimdReal                         sin_S, cos_S;
    SimdReal                         sf_i_S, msf_l_S;
    alignas(GMX_SIMD_ALIGNMENT) real pbc_simd[9 * GMX_SIMD_REAL_WIDTH];

    SimdReal pi_S(M_PI);
    SimdReal one_S(1.0);

    set_pbc_simd(pbc, pbc_simd);

    /* nbonds is the number of dihedrals times nfa1, here we step GMX_SIMD_REAL_WIDTH dihs */
    for (i = 0; (i < nbonds); i += GMX_SIMD_REAL_WIDTH * nfa1)
    {
        /* Collect atoms quadruplets for GMX_SIMD_REAL_WIDTH dihedrals.
         * iu indexes into forceatoms, we should not let iu go beyond nbonds.
         */
        iu = i;
        for (s = 0; s < GMX_SIMD_REAL_WIDTH; s++)
        {
            type  = forceatoms[iu];
            ai[s] = forceatoms[iu + 1];
            aj[s] = forceatoms[iu + 2];
            ak[s] = forceatoms[iu + 3];
            al[s] = forceatoms[iu + 4];

            /* At the end fill the arrays with the last atoms and 0 params */
            if (i + s * nfa1 < nbonds)
            {
                /* We don't need the first parameter, since that's a constant
                 * which only affects the energies, not the forces.
                 */
                for (j = 1; j < NR_RBDIHS; j++)
                {
                    parm[j * GMX_SIMD_REAL_WIDTH + s] = forceparams[type].rbdihs.rbcA[j];
                }

                if (iu + nfa1 < nbonds)
                {
                    iu += nfa1;
                }
            }
            else
            {
                for (j = 1; j < NR_RBDIHS; j++)
                {
                    parm[j * GMX_SIMD_REAL_WIDTH + s] = 0;
                }
            }
        }

        /* Calculate GMX_SIMD_REAL_WIDTH dihedral angles at once */
        dih_angle_simd(
                x, ai, aj, ak, al, pbc_simd, &phi_S, &mx_S, &my_S, &mz_S, &nx_S, &ny_S, &nz_S, &nrkj_m2_S, &nrkj_n2_S, &p_S, &q_S);

        /* Change to polymer convention */
        phi_S = phi_S - pi_S;

        sincos(phi_S, &sin_S, &cos_S);

        ddphi_S  = setZero();
        c_S      = one_S;
        cosfac_S = one_S;
        for (j = 1; j < NR_RBDIHS; j++)
        {
            parm_S   = load<SimdReal>(parm + j * GMX_SIMD_REAL_WIDTH);
            ddphi_S  = fma(c_S * parm_S, cosfac_S, ddphi_S);
            cosfac_S = cosfac_S * cos_S;
            c_S      = c_S + one_S;
        }

        /* Note that here we do not use the minus sign which is present
         * in the normal RB code. This is corrected for through (m)sf below.
         */
        ddphi_S = ddphi_S * sin_S;

        sf_i_S  = ddphi_S * nrkj_m2_S;
        msf_l_S = ddphi_S * nrkj_n2_S;

        /* After this m?_S will contain f[i] */
        mx_S = sf_i_S * mx_S;
        my_S = sf_i_S * my_S;
        mz_S = sf_i_S * mz_S;

        /* After this m?_S will contain -f[l] */
        nx_S = msf_l_S * nx_S;
        ny_S = msf_l_S * ny_S;
        nz_S = msf_l_S * nz_S;

        do_dih_fup_noshiftf_simd(ai, aj, ak, al, p_S, q_S, mx_S, my_S, mz_S, nx_S, ny_S, nz_S, f);
    }

    return 0;
}

#endif // GMX_SIMD_HAVE_REAL


template<typename Real>
static inline void pcffClass2Cross(const Real a[DIM], const Real b[DIM], Real c[DIM])
{
    c[XX] = a[YY] * b[ZZ] - a[ZZ] * b[YY];
    c[YY] = a[ZZ] * b[XX] - a[XX] * b[ZZ];
    c[ZZ] = a[XX] * b[YY] - a[YY] * b[XX];
}

template<typename Real>
static inline Real pcffClass2Dot(const Real a[DIM], const Real b[DIM])
{
    return a[XX] * b[XX] + a[YY] * b[YY] + a[ZZ] * b[ZZ];
}

static inline double pcffClass2DotDouble(const real a[DIM], const real b[DIM])
{
    return static_cast<double>(a[XX]) * static_cast<double>(b[XX])
           + static_cast<double>(a[YY]) * static_cast<double>(b[YY])
           + static_cast<double>(a[ZZ]) * static_cast<double>(b[ZZ]);
}

static inline real clampedAcos(const real value)
{
    return std::acos(std::clamp(value, -1.0_real, 1.0_real));
}

template<typename Real>
static inline Real invCosFromSinArgument(const Real value)
{
    const Real cosSq = std::max(Real(1) - value * value, static_cast<Real>(GMX_REAL_EPS));
    return gmx::invsqrt(cosSq);
}

template<BondedKernelFlavor flavor>
real dihedral_class2(int             nbonds,
                     const t_iatom   forceatoms[],
                     const t_iparams forceparams[],
                     const rvec      x[],
                     rvec4           f[],
                     rvec            fshift[],
                     const t_pbc*    pbc,
                     real gmx_unused lambda,
                     real* /*dvdlambda*/,
                     gmx::ArrayRef<const real> /*charge*/,
                     t_fcdata gmx_unused*     fcd,
                     t_disresdata gmx_unused* disresdata,
                     t_oriresdata gmx_unused* oriresdata,
                     int gmx_unused*          global_atom_index)
{
    constexpr real c_small = 1.0e-7_real;
    const double   cSmall        = static_cast<double>(c_small);
    const double   cSmallSquared = cSmall * cSmall;
    const double   angleSinFloor = std::max(cSmall, pcffClass2LinearAngleSinFloor());
    const double   angleSinFloorSquared = angleSinFloor * angleSinFloor;
    const bool     angleFloorMatchesEnergyFloor = (angleSinFloor == cSmall);

    real vtot = 0;
    const bool traceEnabled = pcffClass2TraceEnabled();
    const bool doubleAccumulate = pcffClass2DihedralDoubleAccumulationEnabled();
    std::vector<std::array<double, DIM>> forceAcc;
    std::array<std::array<double, DIM>, c_numShiftVectors> shiftAcc = {};
    if (doubleAccumulate)
    {
        const int maxAtomIndex = pcffClass2DihedralMaxAtomIndex(nbonds, forceatoms);
        if (maxAtomIndex >= 0)
        {
            forceAcc.resize(static_cast<size_t>(maxAtomIndex + 1));
        }
    }

    int    cachedPhaseType = -1;
    double cachedCosPhi1   = 1.0;
    double cachedSinPhi1   = 0.0;
    double cachedCosPhi2   = 1.0;
    double cachedSinPhi2   = 0.0;
    double cachedCosPhi3   = 1.0;
    double cachedSinPhi3   = 0.0;
    bool   cachedHasPrimaryTorsion1        = false;
    bool   cachedHasPrimaryTorsion2        = false;
    bool   cachedHasPrimaryTorsion3        = false;
    bool   cachedHasMiddleBondTorsion      = false;
    bool   cachedHasEndBondTorsion1        = false;
    bool   cachedHasEndBondTorsion2        = false;
    bool   cachedHasAngleTorsion1          = false;
    bool   cachedHasAngleTorsion2          = false;
    bool   cachedHasAngleAngleTorsion      = false;
    bool   cachedHasBondBond13Torsion      = false;
    bool   cachedNeedsBondTorsionDerivatives = false;
    bool   cachedNeedsAngleTorsionDerivatives = false;
    bool   cachedNeedsPhiMultiples         = false;

    for (int n = 0; n < nbonds;)
    {
        const int type = forceatoms[n++];
        const int ai   = forceatoms[n++];
        const int aj   = forceatoms[n++];
        const int ak   = forceatoms[n++];
        const int al   = forceatoms[n++];

        const auto& params = forceparams[type].dihedral_class2;
        if (type != cachedPhaseType)
        {
            pcffClass2PhaseSinCos(params.phi1, &cachedCosPhi1, &cachedSinPhi1);
            pcffClass2PhaseSinCos(params.phi2, &cachedCosPhi2, &cachedSinPhi2);
            pcffClass2PhaseSinCos(params.phi3, &cachedCosPhi3, &cachedSinPhi3);
            cachedHasPrimaryTorsion1 = params.k1 != 0.0;
            cachedHasPrimaryTorsion2 = params.k2 != 0.0;
            cachedHasPrimaryTorsion3 = params.k3 != 0.0;
            cachedHasMiddleBondTorsion =
                    params.mbt_f1 != 0.0 || params.mbt_f2 != 0.0 || params.mbt_f3 != 0.0;
            cachedHasEndBondTorsion1 =
                    params.ebt_f1_1 != 0.0 || params.ebt_f2_1 != 0.0 || params.ebt_f3_1 != 0.0;
            cachedHasEndBondTorsion2 =
                    params.ebt_f1_2 != 0.0 || params.ebt_f2_2 != 0.0 || params.ebt_f3_2 != 0.0;
            cachedHasAngleTorsion1 =
                    params.at_f1_1 != 0.0 || params.at_f2_1 != 0.0 || params.at_f3_1 != 0.0;
            cachedHasAngleTorsion2 =
                    params.at_f1_2 != 0.0 || params.at_f2_2 != 0.0 || params.at_f3_2 != 0.0;
            cachedHasAngleAngleTorsion = params.aat_k != 0.0;
            cachedHasBondBond13Torsion = std::abs(params.bb13t_k) > cSmall;
            cachedNeedsBondTorsionDerivatives =
                    cachedHasMiddleBondTorsion || cachedHasEndBondTorsion1 || cachedHasEndBondTorsion2;
            cachedNeedsAngleTorsionDerivatives =
                    cachedHasAngleTorsion1 || cachedHasAngleTorsion2 || cachedHasAngleAngleTorsion;
            cachedNeedsPhiMultiples = cachedHasPrimaryTorsion2 || cachedHasPrimaryTorsion3
                                      || cachedNeedsBondTorsionDerivatives
                                      || cachedNeedsAngleTorsionDerivatives;
            cachedPhaseType = type;
        }
        const bool hasPrimaryTorsion1 = cachedHasPrimaryTorsion1;
        const bool hasPrimaryTorsion2 = cachedHasPrimaryTorsion2;
        const bool hasPrimaryTorsion3 = cachedHasPrimaryTorsion3;
        const bool hasMiddleBondTorsion = cachedHasMiddleBondTorsion;
        const bool hasEndBondTorsion1 = cachedHasEndBondTorsion1;
        const bool hasEndBondTorsion2 = cachedHasEndBondTorsion2;
        const bool hasAngleTorsion1 = cachedHasAngleTorsion1;
        const bool hasAngleTorsion2 = cachedHasAngleTorsion2;
        const bool hasAngleAngleTorsion = cachedHasAngleAngleTorsion;
        const bool hasBondBond13Torsion = cachedHasBondBond13Torsion;
        const bool needsBondTorsionDerivatives = cachedNeedsBondTorsionDerivatives;
        const bool needsAngleTorsionDerivatives = cachedNeedsAngleTorsionDerivatives;
        const bool needsPhiMultiples = cachedNeedsPhiMultiples;

        rvec vb1, vb2, vb3;
        const int t1 = pcffClass2RvecSub(pbc, x[ai], x[aj], vb1);
        const int t2 = pcffClass2RvecSub(pbc, x[ak], x[aj], vb2);
        pcffClass2RvecSub(pbc, x[al], x[ak], vb3);

        const double vb2xm = -static_cast<double>(vb2[XX]);
        const double vb2ym = -static_cast<double>(vb2[YY]);
        const double vb2zm = -static_cast<double>(vb2[ZZ]);

        const double r1mag2 = pcffClass2DotDouble(vb1, vb1);
        const double r2mag2 = pcffClass2DotDouble(vb2, vb2);
        const double r3mag2 = pcffClass2DotDouble(vb3, vb3);
        const double rb1    = gmx::invsqrt(r1mag2);
        const double rb2    = gmx::invsqrt(r2mag2);
        const double rb3    = gmx::invsqrt(r3mag2);
        const double sb1    = rb1 * rb1;
        const double sb2    = rb2 * rb2;
        const double sb3    = rb3 * rb3;
        const double r1     = r1mag2 * rb1;
        const double r2     = r2mag2 * rb2;
        const double r3     = r3mag2 * rb3;

        double c0      = pcffClass2DotDouble(vb1, vb3) * rb1 * rb3;
        const double r12c1 = rb1 * rb2;
        const double r12c2 = rb2 * rb3;
        double costh12 = pcffClass2DotDouble(vb1, vb2) * r12c1;
        double costh13 = c0;
        double costh23 = (vb2xm * static_cast<double>(vb3[XX]) + vb2ym * static_cast<double>(vb3[YY])
                          + vb2zm * static_cast<double>(vb3[ZZ]))
                         * r12c2;

        costh12 = std::clamp(costh12, -1.0, 1.0);
        costh13 = std::clamp(costh13, -1.0, 1.0);
        costh23 = std::clamp(costh23, -1.0, 1.0);
        c0      = costh13;

        const double sinSq12   = std::max(1.0 - costh12 * costh12, 0.0);
        const double sc1Energy = gmx::invsqrt(std::max(sinSq12, cSmallSquared));

        const double sinSq23   = std::max(1.0 - costh23 * costh23, 0.0);
        const double sc2Energy = gmx::invsqrt(std::max(sinSq23, cSmallSquared));

        double s1  = sc1Energy * sc1Energy;
        double s2  = sc2Energy * sc2Energy;
        double s12 = sc1Energy * sc2Energy;
        double c = std::clamp((c0 + costh12 * costh23) * s12, -1.0, 1.0);

        const double cosphi = c;

        const double sinPhiSq  = std::max(1.0 - c * c, 0.0);
        const double absSinPhi = std::sqrt(sinPhiSq);
        double       sinphi    = std::max(absSinPhi, cSmall);
        double       sinphiForMultiples = absSinPhi;
        double       invSinPhi = gmx::invsqrt(std::max(sinPhiSq, cSmallSquared));

        const double n123x = static_cast<double>(vb1[YY]) * static_cast<double>(vb2[ZZ])
                             - static_cast<double>(vb1[ZZ]) * static_cast<double>(vb2[YY]);
        const double n123y = static_cast<double>(vb1[ZZ]) * static_cast<double>(vb2[XX])
                             - static_cast<double>(vb1[XX]) * static_cast<double>(vb2[ZZ]);
        const double n123z = static_cast<double>(vb1[XX]) * static_cast<double>(vb2[YY])
                             - static_cast<double>(vb1[YY]) * static_cast<double>(vb2[XX]);
        const double n123DotVb3 = n123x * static_cast<double>(vb3[XX])
                                  + n123y * static_cast<double>(vb3[YY])
                                  + n123z * static_cast<double>(vb3[ZZ]);
        if (n123DotVb3 > 0.0_real)
        {
            sinphi = -sinphi;
            sinphiForMultiples = -sinphiForMultiples;
            invSinPhi = -invSinPhi;
        }

        const double sc1 = angleFloorMatchesEnergyFloor
                                   ? sc1Energy
                                   : gmx::invsqrt(std::max(sinSq12, angleSinFloorSquared));
        const double sc2 = angleFloorMatchesEnergyFloor
                                   ? sc2Energy
                                   : gmx::invsqrt(std::max(sinSq23, angleSinFloorSquared));
        s1               = sc1 * sc1;
        s2               = sc2 * sc2;
        s12              = sc1 * sc2;

        const double a11 = -c * sb1 * s1;
        const double a22 = sb2 * (2.0 * costh13 * s12 - c * (s1 + s2));
        const double a33 = -c * sb3 * s2;
        const double a12 = r12c1 * (costh12 * c * s1 + costh23 * s12);
        const double a13 = rb1 * rb3 * s12;
        const double a23 = r12c2 * (-costh23 * c * s2 - costh12 * s12);

        const double sx1  = a11 * vb1[XX] + a12 * vb2[XX] + a13 * vb3[XX];
        const double sx2  = a12 * vb1[XX] + a22 * vb2[XX] + a23 * vb3[XX];
        const double sx12 = a13 * vb1[XX] + a23 * vb2[XX] + a33 * vb3[XX];
        const double sy1  = a11 * vb1[YY] + a12 * vb2[YY] + a13 * vb3[YY];
        const double sy2  = a12 * vb1[YY] + a22 * vb2[YY] + a23 * vb3[YY];
        const double sy12 = a13 * vb1[YY] + a23 * vb2[YY] + a33 * vb3[YY];
        const double sz1  = a11 * vb1[ZZ] + a12 * vb2[ZZ] + a13 * vb3[ZZ];
        const double sz2  = a12 * vb1[ZZ] + a22 * vb2[ZZ] + a23 * vb3[ZZ];
        const double sz12 = a13 * vb1[ZZ] + a23 * vb2[ZZ] + a33 * vb3[ZZ];

        double dcosphidr[4][DIM];
        double dphidr[4][DIM];
        dcosphidr[0][XX] = -sx1;
        dcosphidr[0][YY] = -sy1;
        dcosphidr[0][ZZ] = -sz1;
        dcosphidr[1][XX] = sx2 + sx1;
        dcosphidr[1][YY] = sy2 + sy1;
        dcosphidr[1][ZZ] = sz2 + sz1;
        dcosphidr[2][XX] = sx12 - sx2;
        dcosphidr[2][YY] = sy12 - sy2;
        dcosphidr[2][ZZ] = sz12 - sz2;
        dcosphidr[3][XX] = -sx12;
        dcosphidr[3][YY] = -sy12;
        dcosphidr[3][ZZ] = -sz12;

        for (int i = 0; i < 4; i++)
        {
            for (int j = 0; j < DIM; j++)
            {
                dphidr[i][j] = -dcosphidr[i][j] * invSinPhi;
            }
        }

        double fabcd[4][DIM] = { { 0 } };

        const double cos2phi = needsPhiMultiples ? 2.0 * cosphi * cosphi - 1.0 : 0.0;
        const double cos3phi = needsPhiMultiples ? cosphi * (4.0 * cosphi * cosphi - 3.0) : 0.0;
        const double sin2phi = needsPhiMultiples ? 2.0 * sinphiForMultiples * cosphi : 0.0;
        const double sin3phi =
                needsPhiMultiples ? sinphiForMultiples * (3.0 - 4.0 * sinphiForMultiples * sinphiForMultiples) : 0.0;

        double deDihedral = 0.0;
        double gmx_unused dihedralEnergy = 0.0;
        if (hasPrimaryTorsion1)
        {
            if constexpr (computeEnergy(flavor))
            {
                const double cosD1 = cosphi * cachedCosPhi1 + sinphiForMultiples * cachedSinPhi1;
                dihedralEnergy += params.k1 * (1.0 - cosD1);
            }
            const double sinD1 = sinphiForMultiples * cachedCosPhi1 - cosphi * cachedSinPhi1;
            deDihedral += params.k1 * sinD1;
        }
        if (hasPrimaryTorsion2)
        {
            if constexpr (computeEnergy(flavor))
            {
                const double cosD2 = cos2phi * cachedCosPhi2 + sin2phi * cachedSinPhi2;
                dihedralEnergy += params.k2 * (1.0 - cosD2);
            }
            const double sinD2 = sin2phi * cachedCosPhi2 - cos2phi * cachedSinPhi2;
            deDihedral += 2.0 * params.k2 * sinD2;
        }
        if (hasPrimaryTorsion3)
        {
            if constexpr (computeEnergy(flavor))
            {
                const double cosD3 = cos3phi * cachedCosPhi3 + sin3phi * cachedSinPhi3;
                dihedralEnergy += params.k3 * (1.0 - cosD3);
            }
            const double sinD3 = sin3phi * cachedCosPhi3 - cos3phi * cachedSinPhi3;
            deDihedral += 3.0 * params.k3 * sinD3;
        }
        if constexpr (computeEnergy(flavor))
        {
            vtot += static_cast<real>(dihedralEnergy);
        }
        for (int i = 0; i < 4; i++)
        {
            for (int j = 0; j < DIM; j++)
            {
                fabcd[i][j] = deDihedral * dphidr[i][j];
            }
        }

        double dthetadr[2][4][DIM];
        if (needsAngleTorsionDerivatives)
        {
            std::fill(&dthetadr[0][0][0], &dthetadr[0][0][0] + 2 * 4 * DIM, 0.0);

            const double t1l = costh12 * sb1;
            const double t2l = costh23 * sb2;
            const double t3l = costh12 * sb2;
            const double t4l = costh23 * sb3;

            dthetadr[0][0][XX] = sc1 * (t1l * vb1[XX] - vb2[XX] * r12c1);
            dthetadr[0][0][YY] = sc1 * (t1l * vb1[YY] - vb2[YY] * r12c1);
            dthetadr[0][0][ZZ] = sc1 * (t1l * vb1[ZZ] - vb2[ZZ] * r12c1);
            dthetadr[0][1][XX] = sc1 * ((-t1l * vb1[XX]) + (vb2[XX] * r12c1) + (-t3l * vb2[XX]) + (vb1[XX] * r12c1));
            dthetadr[0][1][YY] = sc1 * ((-t1l * vb1[YY]) + (vb2[YY] * r12c1) + (-t3l * vb2[YY]) + (vb1[YY] * r12c1));
            dthetadr[0][1][ZZ] = sc1 * ((-t1l * vb1[ZZ]) + (vb2[ZZ] * r12c1) + (-t3l * vb2[ZZ]) + (vb1[ZZ] * r12c1));
            dthetadr[0][2][XX] = sc1 * (t3l * vb2[XX] - vb1[XX] * r12c1);
            dthetadr[0][2][YY] = sc1 * (t3l * vb2[YY] - vb1[YY] * r12c1);
            dthetadr[0][2][ZZ] = sc1 * (t3l * vb2[ZZ] - vb1[ZZ] * r12c1);

            dthetadr[1][1][XX] = sc2 * (t2l * vb2[XX] + vb3[XX] * r12c2);
            dthetadr[1][1][YY] = sc2 * (t2l * vb2[YY] + vb3[YY] * r12c2);
            dthetadr[1][1][ZZ] = sc2 * (t2l * vb2[ZZ] + vb3[ZZ] * r12c2);
            dthetadr[1][2][XX] =
                    sc2 * ((-t2l * vb2[XX]) - (vb3[XX] * r12c2) + (t4l * vb3[XX]) + (vb2[XX] * r12c2));
            dthetadr[1][2][YY] =
                    sc2 * ((-t2l * vb2[YY]) - (vb3[YY] * r12c2) + (t4l * vb3[YY]) + (vb2[YY] * r12c2));
            dthetadr[1][2][ZZ] =
                    sc2 * ((-t2l * vb2[ZZ]) - (vb3[ZZ] * r12c2) + (t4l * vb3[ZZ]) + (vb2[ZZ] * r12c2));
            dthetadr[1][3][XX] = -sc2 * (t4l * vb3[XX] + vb2[XX] * r12c2);
            dthetadr[1][3][YY] = -sc2 * (t4l * vb3[YY] + vb2[YY] * r12c2);
            dthetadr[1][3][ZZ] = -sc2 * (t4l * vb3[ZZ] + vb2[ZZ] * r12c2);
        }

        double dbonddr[3][4][DIM];
        if (needsBondTorsionDerivatives)
        {
            std::fill(&dbonddr[0][0][0], &dbonddr[0][0][0] + 3 * 4 * DIM, 0.0);

            dbonddr[0][0][XX] = vb1[XX] * rb1;
            dbonddr[0][0][YY] = vb1[YY] * rb1;
            dbonddr[0][0][ZZ] = vb1[ZZ] * rb1;
            dbonddr[0][1][XX] = -vb1[XX] * rb1;
            dbonddr[0][1][YY] = -vb1[YY] * rb1;
            dbonddr[0][1][ZZ] = -vb1[ZZ] * rb1;

            dbonddr[1][1][XX] = vb2[XX] * rb2;
            dbonddr[1][1][YY] = vb2[YY] * rb2;
            dbonddr[1][1][ZZ] = vb2[ZZ] * rb2;
            dbonddr[1][2][XX] = -vb2[XX] * rb2;
            dbonddr[1][2][YY] = -vb2[YY] * rb2;
            dbonddr[1][2][ZZ] = -vb2[ZZ] * rb2;

            dbonddr[2][2][XX] = vb3[XX] * rb3;
            dbonddr[2][2][YY] = vb3[YY] * rb3;
            dbonddr[2][2][ZZ] = vb3[ZZ] * rb3;
            dbonddr[2][3][XX] = -vb3[XX] * rb3;
            dbonddr[2][3][YY] = -vb3[YY] * rb3;
            dbonddr[2][3][ZZ] = -vb3[ZZ] * rb3;
        }

        double bt1 = 0.0;
        double bt2 = 0.0;
        double bt3 = 0.0;
        double sumbte = 0.0;
        double sumbtf = 0.0;
        double db     = 0.0;

        if (hasMiddleBondTorsion)
        {
            bt1    = params.mbt_f1 * cosphi;
            bt2    = params.mbt_f2 * cos2phi;
            bt3    = params.mbt_f3 * cos3phi;
            sumbte = bt1 + bt2 + bt3;
            db     = r2 - params.mbt_r0;
            if constexpr (computeEnergy(flavor))
            {
                vtot += static_cast<real>(db * sumbte);
            }

            bt1    = -params.mbt_f1 * sinphi;
            bt2    = -2.0 * params.mbt_f2 * sin2phi;
            bt3    = -3.0 * params.mbt_f3 * sin3phi;
            sumbtf = bt1 + bt2 + bt3;
            for (int i = 0; i < 4; i++)
            {
                for (int j = 0; j < DIM; j++)
                {
                    fabcd[i][j] += db * sumbtf * dphidr[i][j] + sumbte * dbonddr[1][i][j];
                }
            }
        }

        if (hasEndBondTorsion1)
        {
            bt1    = params.ebt_f1_1 * cosphi;
            bt2    = params.ebt_f2_1 * cos2phi;
            bt3    = params.ebt_f3_1 * cos3phi;
            sumbte = bt1 + bt2 + bt3;
            db     = r1 - params.ebt_r0_1;
            if constexpr (computeEnergy(flavor))
            {
                vtot += static_cast<real>(db * sumbte);
            }

            bt1    = params.ebt_f1_1 * sinphi;
            bt2    = 2.0 * params.ebt_f2_1 * sin2phi;
            bt3    = 3.0 * params.ebt_f3_1 * sin3phi;
            sumbtf = bt1 + bt2 + bt3;
            for (int i = 0; i < 4; i++)
            {
                for (int j = 0; j < DIM; j++)
                {
                    fabcd[i][j] -= db * sumbtf * dphidr[i][j] + sumbte * dbonddr[0][i][j];
                }
            }
        }

        if (hasEndBondTorsion2)
        {
            bt1    = params.ebt_f1_2 * cosphi;
            bt2    = params.ebt_f2_2 * cos2phi;
            bt3    = params.ebt_f3_2 * cos3phi;
            sumbte = bt1 + bt2 + bt3;
            db     = r3 - params.ebt_r0_2;
            if constexpr (computeEnergy(flavor))
            {
                vtot += static_cast<real>(db * sumbte);
            }

            bt1    = -params.ebt_f1_2 * sinphi;
            bt2    = -2.0 * params.ebt_f2_2 * sin2phi;
            bt3    = -3.0 * params.ebt_f3_2 * sin3phi;
            sumbtf = bt1 + bt2 + bt3;
            for (int i = 0; i < 4; i++)
            {
                for (int j = 0; j < DIM; j++)
                {
                    fabcd[i][j] += db * sumbtf * dphidr[i][j] + sumbte * dbonddr[2][i][j];
                }
            }
        }

        const double theta12 = needsAngleTorsionDerivatives ? std::acos(costh12) : 0.0;
        const double theta23 = needsAngleTorsionDerivatives ? std::acos(costh23) : 0.0;
        if (hasAngleTorsion1)
        {
            double at1 = params.at_f1_1 * cosphi;
            double at2 = params.at_f2_1 * cos2phi;
            double at3 = params.at_f3_1 * cos3phi;
            sumbte   = at1 + at2 + at3;
            double da  = theta12 - params.at_theta0_1;
            if constexpr (computeEnergy(flavor))
            {
                vtot += static_cast<real>(da * sumbte);
            }

            bt1    = params.at_f1_1 * sinphi;
            bt2    = 2.0 * params.at_f2_1 * sin2phi;
            bt3    = 3.0 * params.at_f3_1 * sin3phi;
            sumbtf = bt1 + bt2 + bt3;
            for (int i = 0; i < 4; i++)
            {
                for (int j = 0; j < DIM; j++)
                {
                    fabcd[i][j] -= da * sumbtf * dphidr[i][j] + sumbte * dthetadr[0][i][j];
                }
            }
        }

        if (hasAngleTorsion2)
        {
            double at1 = params.at_f1_2 * cosphi;
            double at2 = params.at_f2_2 * cos2phi;
            double at3 = params.at_f3_2 * cos3phi;
            sumbte = at1 + at2 + at3;
            double da = theta23 - params.at_theta0_2;
            if constexpr (computeEnergy(flavor))
            {
                vtot += static_cast<real>(da * sumbte);
            }

            bt1    = -params.at_f1_2 * sinphi;
            bt2    = -2.0 * params.at_f2_2 * sin2phi;
            bt3    = -3.0 * params.at_f3_2 * sin3phi;
            sumbtf = bt1 + bt2 + bt3;
            for (int i = 0; i < 4; i++)
            {
                for (int j = 0; j < DIM; j++)
                {
                    fabcd[i][j] += da * sumbtf * dphidr[i][j] + sumbte * dthetadr[1][i][j];
                }
            }
        }

        if (hasAngleAngleTorsion)
        {
            const double da1 = theta12 - params.aat_theta0_1;
            const double da2 = theta23 - params.aat_theta0_2;
            if constexpr (computeEnergy(flavor))
            {
                vtot += static_cast<real>(params.aat_k * da1 * da2 * cosphi);
            }
            for (int i = 0; i < 4; i++)
            {
                for (int j = 0; j < DIM; j++)
                {
                    fabcd[i][j] -= params.aat_k
                                   * (cosphi * (da2 * dthetadr[0][i][j] - da1 * dthetadr[1][i][j])
                                      + sinphi * da1 * da2 * dphidr[i][j]);
                }
            }
        }

        if (hasBondBond13Torsion)
        {
            const double dr1 = r1 - params.bb13t_r10;
            const double dr2 = r3 - params.bb13t_r30;
            const double tk1 = -params.bb13t_k * dr1 * rb3;
            const double tk2 = -params.bb13t_k * dr2 * rb1;

            if constexpr (computeEnergy(flavor))
            {
                vtot += static_cast<real>(params.bb13t_k * dr1 * dr2);
            }

            fabcd[0][XX] += tk2 * vb1[XX];
            fabcd[0][YY] += tk2 * vb1[YY];
            fabcd[0][ZZ] += tk2 * vb1[ZZ];
            fabcd[1][XX] -= tk2 * vb1[XX];
            fabcd[1][YY] -= tk2 * vb1[YY];
            fabcd[1][ZZ] -= tk2 * vb1[ZZ];
            fabcd[2][XX] -= tk1 * vb3[XX];
            fabcd[2][YY] -= tk1 * vb3[YY];
            fabcd[2][ZZ] -= tk1 * vb3[ZZ];
            fabcd[3][XX] += tk1 * vb3[XX];
            fabcd[3][YY] += tk1 * vb3[YY];
            fabcd[3][ZZ] += tk1 * vb3[ZZ];
        }

        if (traceEnabled)
        {
            const int traceAtoms[4] = { ai, aj, ak, al };
            pcffClass2TraceInteraction(
                    "dihedral_class2", type, traceAtoms, 4, fabcd, global_atom_index);
        }

        if (doubleAccumulate)
        {
            for (int m = 0; m < DIM; m++)
            {
                forceAcc[ai][m] += fabcd[0][m];
                forceAcc[aj][m] += fabcd[1][m];
                forceAcc[ak][m] += fabcd[2][m];
                forceAcc[al][m] += fabcd[3][m];
            }
        }
        else
        {
            for (int m = 0; m < DIM; m++)
            {
                f[ai][m] += static_cast<real>(fabcd[0][m]);
                f[aj][m] += static_cast<real>(fabcd[1][m]);
                f[ak][m] += static_cast<real>(fabcd[2][m]);
                f[al][m] += static_cast<real>(fabcd[3][m]);
            }
        }

        if constexpr (computeVirial(flavor))
        {
            rvec h;
            const int t3 = pbc ? pcffClass2RvecSub(pbc, x[al], x[aj], h) : c_centralShiftIndex;
            if (doubleAccumulate)
            {
                for (int m = 0; m < DIM; m++)
                {
                    shiftAcc[t1][m] += fabcd[0][m];
                    shiftAcc[c_centralShiftIndex][m] += fabcd[1][m];
                    shiftAcc[t2][m] += fabcd[2][m];
                    shiftAcc[t3][m] += fabcd[3][m];
                }
            }
            else
            {
                for (int m = 0; m < DIM; m++)
                {
                    fshift[t1][m] += static_cast<real>(fabcd[0][m]);
                    fshift[c_centralShiftIndex][m] += static_cast<real>(fabcd[1][m]);
                    fshift[t2][m] += static_cast<real>(fabcd[2][m]);
                    fshift[t3][m] += static_cast<real>(fabcd[3][m]);
                }
            }
        }
    }

    if (doubleAccumulate)
    {
        for (int atom = 0; atom < static_cast<int>(forceAcc.size()); atom++)
        {
            for (int m = 0; m < DIM; m++)
            {
                f[atom][m] += static_cast<real>(forceAcc[atom][m]);
            }
        }
        if constexpr (computeVirial(flavor))
        {
            for (int shift = 0; shift < c_numShiftVectors; shift++)
            {
                for (int m = 0; m < DIM; m++)
                {
                    fshift[shift][m] += static_cast<real>(shiftAcc[shift][m]);
                }
            }
        }
    }

    return vtot;
}

template<BondedKernelFlavor flavor>
real improper_class2(int             nbonds,
                     const t_iatom   forceatoms[],
                     const t_iparams forceparams[],
                     const rvec      x[],
                     rvec4           f[],
                     rvec            fshift[],
                     const t_pbc*    pbc,
                     real gmx_unused lambda,
                     real* /*dvdlambda*/,
                     gmx::ArrayRef<const real> /*charge*/,
                     t_fcdata gmx_unused*     fcd,
                     t_disresdata gmx_unused* disresdata,
                     t_oriresdata gmx_unused* oriresdata,
                     int*                     global_atom_index)
{
    real vtot = 0;
    const bool traceEnabled = pcffClass2TraceEnabled();

    for (int n = 0; n < nbonds;)
    {
        const int type = forceatoms[n++];
        const int ai   = forceatoms[n++];
        const int aj   = forceatoms[n++];
        const int ak   = forceatoms[n++];
        const int al   = forceatoms[n++];

        const auto& params = forceparams[type].improper_class2;
        const bool  hasChiTerm = params.k0 != 0;
        const bool  hasAngleAngleTerm1 = params.aa_k1 != 0;
        const bool  hasAngleAngleTerm2 = params.aa_k2 != 0;
        const bool  hasAngleAngleTerm3 = params.aa_k3 != 0;
        const bool  hasAngleAngleTerm  = hasAngleAngleTerm1 || hasAngleAngleTerm2 || hasAngleAngleTerm3;
        if (!hasChiTerm && !hasAngleAngleTerm)
        {
            continue;
        }

        rvec delrReal[3];
        const int t1 = pcffClass2RvecSub(pbc, x[ai], x[aj], delrReal[0]);
        const int t2 = pcffClass2RvecSub(pbc, x[ak], x[aj], delrReal[1]);
        const int t3 = pcffClass2RvecSub(pbc, x[al], x[aj], delrReal[2]);

        double delr[3][DIM];
        for (int i = 0; i < 3; i++)
        {
            for (int m = 0; m < DIM; m++)
            {
                delr[i][m] = delrReal[i][m];
            }
        }

        double fabcd[4][DIM] = { { 0 } };

        double rinvmag[3] = {};
        double rmag2[3] = {};
        double costheta[3] = {};
        double cossqtheta[3] = {};
        double sinsqtheta[3] = {};
        double invstheta[3] = {};
        if (hasChiTerm || hasAngleAngleTerm)
        {
            for (int i = 0; i < 3; i++)
            {
                rmag2[i]   = pcffClass2Dot(delr[i], delr[i]);
                rinvmag[i] = gmx::invsqrt(rmag2[i]);
            }

            costheta[0] = pcffClass2Dot(delr[0], delr[1]) * rinvmag[0] * rinvmag[1];
            costheta[1] = pcffClass2Dot(delr[1], delr[2]) * rinvmag[1] * rinvmag[2];
            costheta[2] = pcffClass2Dot(delr[0], delr[2]) * rinvmag[0] * rinvmag[2];

            for (int i = 0; i < 3; i++)
            {
                if (hasChiTerm && costheta[i] <= -1.0)
                {
                    gmx_fatal(FARGS,
                              "Class2 improper undefined for linear geometry in atoms %d %d %d %d",
                              glatnr(global_atom_index, ai),
                              glatnr(global_atom_index, aj),
                              glatnr(global_atom_index, ak),
                              glatnr(global_atom_index, al));
                }
                costheta[i]   = std::clamp(costheta[i], -1.0, 1.0);
                cossqtheta[i] = costheta[i] * costheta[i];
                sinsqtheta[i] = std::max(1.0 - cossqtheta[i], 0.0);
                invstheta[i]  = gmx::invsqrt(sinsqtheta[i]);
            }
        }

        if (hasChiTerm)
        {
            double rABxrCB[DIM], rDBxrAB[DIM], rCBxrDB[DIM];
            double ddelr[3][4]      = { { 0 } };
            double dr[3][4][DIM]    = { { { 0 } } };
            double dinvr[3][4][DIM] = { { { 0 } } };
            double dthetadr[3][4][DIM] = { { { 0 } } };
            double dinvsth[3][4][DIM]  = { { { 0 } } };
            double dinv3r[4][DIM]      = { { 0 } };
            double dinvs3r[3][4][DIM]  = { { { 0 } } };
            double drCBxrDB[DIM], rCBxdrDB[DIM], drDBxrAB[DIM], rDBxdrAB[DIM];
            double drABxrCB[DIM], rABxdrCB[DIM];
            double dd[DIM];
            double fdot[3][4][DIM] = { { { 0 } } };
            double invs3r[3];
            double dtotalchi[4][DIM] = { { 0 } };

            pcffClass2Cross(delr[0], delr[1], rABxrCB);
            pcffClass2Cross(delr[2], delr[0], rDBxrAB);
            pcffClass2Cross(delr[1], delr[2], rCBxrDB);

            const double dotCBDBAB = pcffClass2Dot(rCBxrDB, delr[0]);
            const double dotDBABCB = pcffClass2Dot(rDBxrAB, delr[1]);
            const double dotABCBDB = pcffClass2Dot(rABxrCB, delr[2]);

            const double inv3r = rinvmag[0] * rinvmag[1] * rinvmag[2];
            invs3r[0]        = invstheta[1] * inv3r;
            invs3r[1]        = invstheta[2] * inv3r;
            invs3r[2]        = invstheta[0] * inv3r;

            const double sinChiABCD = dotCBDBAB * invs3r[0];
            const double sinChiCBDA = dotDBABCB * invs3r[1];
            const double sinChiDBAC = dotABCBDB * invs3r[2];
            const double chiABCD    = std::asin(sinChiABCD);
            const double chiCBDA    = std::asin(sinChiCBDA);
            const double chiDBAC    = std::asin(sinChiDBAC);
            const double deltachi = (chiABCD + chiCBDA + chiDBAC) / 3 - params.chi0;
            const double invCosChiABCD = invCosFromSinArgument(sinChiABCD);
            const double invCosChiCBDA = invCosFromSinArgument(sinChiCBDA);
            const double invCosChiDBAC = invCosFromSinArgument(sinChiDBAC);

            if constexpr (computeEnergy(flavor))
            {
                vtot += params.k0 * deltachi * deltachi;
            }

            ddelr[0][0] = 1;
            ddelr[0][1] = -1;
            ddelr[1][1] = -1;
            ddelr[1][2] = 1;
            ddelr[2][1] = -1;
            ddelr[2][3] = 1;

            for (int i = 0; i < 3; i++)
            {
                for (int j = 0; j < 4; j++)
                {
                    for (int k = 0; k < DIM; k++)
                    {
                        dr[i][j][k]    = delr[i][k] * ddelr[i][j] * rinvmag[i];
                        dinvr[i][j][k] = -dr[i][j][k] * rinvmag[i] * rinvmag[i];
                    }
                }
            }

            for (int i = 0; i < 4; i++)
            {
                for (int j = 0; j < DIM; j++)
                {
                    dinv3r[i][j] = rinvmag[1] * (rinvmag[2] * dinvr[0][i][j] + rinvmag[0] * dinvr[2][i][j])
                                   + rinvmag[2] * rinvmag[0] * dinvr[1][i][j];
                }
            }

            double tt1 = costheta[0] * rinvmag[0] * rinvmag[0];
            double tt3 = costheta[0] * rinvmag[1] * rinvmag[1];
            double sc1 = invstheta[0];

            dthetadr[0][0][XX] = sc1 * (tt1 * delr[0][XX] - delr[1][XX] * rinvmag[0] * rinvmag[1]);
            dthetadr[0][0][YY] = sc1 * (tt1 * delr[0][YY] - delr[1][YY] * rinvmag[0] * rinvmag[1]);
            dthetadr[0][0][ZZ] = sc1 * (tt1 * delr[0][ZZ] - delr[1][ZZ] * rinvmag[0] * rinvmag[1]);
            dthetadr[0][1][XX] = -sc1 * (tt1 * delr[0][XX] - delr[1][XX] * rinvmag[0] * rinvmag[1]
                                         + tt3 * delr[1][XX] - delr[0][XX] * rinvmag[0] * rinvmag[1]);
            dthetadr[0][1][YY] = -sc1 * (tt1 * delr[0][YY] - delr[1][YY] * rinvmag[0] * rinvmag[1]
                                         + tt3 * delr[1][YY] - delr[0][YY] * rinvmag[0] * rinvmag[1]);
            dthetadr[0][1][ZZ] = -sc1 * (tt1 * delr[0][ZZ] - delr[1][ZZ] * rinvmag[0] * rinvmag[1]
                                         + tt3 * delr[1][ZZ] - delr[0][ZZ] * rinvmag[0] * rinvmag[1]);
            dthetadr[0][2][XX] = sc1 * (tt3 * delr[1][XX] - delr[0][XX] * rinvmag[0] * rinvmag[1]);
            dthetadr[0][2][YY] = sc1 * (tt3 * delr[1][YY] - delr[0][YY] * rinvmag[0] * rinvmag[1]);
            dthetadr[0][2][ZZ] = sc1 * (tt3 * delr[1][ZZ] - delr[0][ZZ] * rinvmag[0] * rinvmag[1]);

            tt1 = costheta[1] * rinvmag[1] * rinvmag[1];
            tt3 = costheta[1] * rinvmag[2] * rinvmag[2];
            sc1 = invstheta[1];

            dthetadr[1][2][XX] = sc1 * (tt1 * delr[1][XX] - delr[2][XX] * rinvmag[1] * rinvmag[2]);
            dthetadr[1][2][YY] = sc1 * (tt1 * delr[1][YY] - delr[2][YY] * rinvmag[1] * rinvmag[2]);
            dthetadr[1][2][ZZ] = sc1 * (tt1 * delr[1][ZZ] - delr[2][ZZ] * rinvmag[1] * rinvmag[2]);
            dthetadr[1][1][XX] = -sc1 * (tt1 * delr[1][XX] - delr[2][XX] * rinvmag[1] * rinvmag[2]
                                         + tt3 * delr[2][XX] - delr[1][XX] * rinvmag[2] * rinvmag[1]);
            dthetadr[1][1][YY] = -sc1 * (tt1 * delr[1][YY] - delr[2][YY] * rinvmag[1] * rinvmag[2]
                                         + tt3 * delr[2][YY] - delr[1][YY] * rinvmag[2] * rinvmag[1]);
            dthetadr[1][1][ZZ] = -sc1 * (tt1 * delr[1][ZZ] - delr[2][ZZ] * rinvmag[1] * rinvmag[2]
                                         + tt3 * delr[2][ZZ] - delr[1][ZZ] * rinvmag[2] * rinvmag[1]);
            dthetadr[1][3][XX] = sc1 * (tt3 * delr[2][XX] - delr[1][XX] * rinvmag[2] * rinvmag[1]);
            dthetadr[1][3][YY] = sc1 * (tt3 * delr[2][YY] - delr[1][YY] * rinvmag[2] * rinvmag[1]);
            dthetadr[1][3][ZZ] = sc1 * (tt3 * delr[2][ZZ] - delr[1][ZZ] * rinvmag[2] * rinvmag[1]);

            tt1 = costheta[2] * rinvmag[0] * rinvmag[0];
            tt3 = costheta[2] * rinvmag[2] * rinvmag[2];
            sc1 = invstheta[2];

            dthetadr[2][0][XX] = sc1 * (tt1 * delr[0][XX] - delr[2][XX] * rinvmag[0] * rinvmag[2]);
            dthetadr[2][0][YY] = sc1 * (tt1 * delr[0][YY] - delr[2][YY] * rinvmag[0] * rinvmag[2]);
            dthetadr[2][0][ZZ] = sc1 * (tt1 * delr[0][ZZ] - delr[2][ZZ] * rinvmag[0] * rinvmag[2]);
            dthetadr[2][1][XX] = -sc1 * (tt1 * delr[0][XX] - delr[2][XX] * rinvmag[0] * rinvmag[2]
                                         + tt3 * delr[2][XX] - delr[0][XX] * rinvmag[2] * rinvmag[0]);
            dthetadr[2][1][YY] = -sc1 * (tt1 * delr[0][YY] - delr[2][YY] * rinvmag[0] * rinvmag[2]
                                         + tt3 * delr[2][YY] - delr[0][YY] * rinvmag[2] * rinvmag[0]);
            dthetadr[2][1][ZZ] = -sc1 * (tt1 * delr[0][ZZ] - delr[2][ZZ] * rinvmag[0] * rinvmag[2]
                                         + tt3 * delr[2][ZZ] - delr[0][ZZ] * rinvmag[2] * rinvmag[0]);
            dthetadr[2][3][XX] = sc1 * (tt3 * delr[2][XX] - delr[0][XX] * rinvmag[2] * rinvmag[0]);
            dthetadr[2][3][YY] = sc1 * (tt3 * delr[2][YY] - delr[0][YY] * rinvmag[2] * rinvmag[0]);
            dthetadr[2][3][ZZ] = sc1 * (tt3 * delr[2][ZZ] - delr[0][ZZ] * rinvmag[2] * rinvmag[0]);

            for (int i = 0; i < 3; i++)
            {
                const double cossin2 = -costheta[i] * invstheta[i] * invstheta[i];
                for (int j = 0; j < 4; j++)
                {
                    for (int k = 0; k < DIM; k++)
                    {
                        dinvsth[i][j][k] = cossin2 * dthetadr[i][j][k];
                    }
                }
            }

            for (int i = 0; i < 4; i++)
            {
                for (int j = 0; j < DIM; j++)
                {
                    dinvs3r[0][i][j] = invstheta[1] * dinv3r[i][j] + inv3r * dinvsth[1][i][j];
                    dinvs3r[1][i][j] = invstheta[2] * dinv3r[i][j] + inv3r * dinvsth[2][i][j];
                    dinvs3r[2][i][j] = invstheta[0] * dinv3r[i][j] + inv3r * dinvsth[0][i][j];
                }
            }

            double drAB[DIM][4][DIM] = { { { 0 } } };
            double drCB[DIM][4][DIM] = { { { 0 } } };
            double drDB[DIM][4][DIM] = { { { 0 } } };
            for (int i = 0; i < DIM; i++)
            {
                drCB[i][1][i] = -1;
                drAB[i][1][i] = -1;
                drDB[i][1][i] = -1;
                drDB[i][3][i] = 1;
                drCB[i][2][i] = 1;
                drAB[i][0][i] = 1;
            }

            for (int i = 0; i < DIM; i++)
            {
                for (int j = 0; j < 4; j++)
                {
                    pcffClass2Cross(delr[1], drDB[i][j], rCBxdrDB);
                    pcffClass2Cross(drCB[i][j], delr[2], drCBxrDB);
                    for (int k = 0; k < DIM; k++)
                    {
                        dd[k] = rCBxdrDB[k] + drCBxrDB[k];
                    }
                    fdot[0][j][i] = pcffClass2Dot(dd, delr[0]) + pcffClass2Dot(rCBxrDB, drAB[i][j]);

                    pcffClass2Cross(delr[2], drAB[i][j], rDBxdrAB);
                    pcffClass2Cross(drDB[i][j], delr[0], drDBxrAB);
                    for (int k = 0; k < DIM; k++)
                    {
                        dd[k] = rDBxdrAB[k] + drDBxrAB[k];
                    }
                    fdot[1][j][i] = pcffClass2Dot(dd, delr[1]) + pcffClass2Dot(rDBxrAB, drCB[i][j]);

                    pcffClass2Cross(delr[0], drCB[i][j], rABxdrCB);
                    pcffClass2Cross(drAB[i][j], delr[1], drABxrCB);
                    for (int k = 0; k < DIM; k++)
                    {
                        dd[k] = rABxdrCB[k] + drABxrCB[k];
                    }
                    fdot[2][j][i] = pcffClass2Dot(dd, delr[2]) + pcffClass2Dot(rABxrCB, drDB[i][j]);
                }
            }

            for (int i = 0; i < 4; i++)
            {
                for (int j = 0; j < DIM; j++)
                {
                    const double f0 = (fdot[0][i][j] * invs3r[0] + dinvs3r[0][i][j] * dotCBDBAB)
                                      * invCosChiABCD;
                    const double f1 = (fdot[1][i][j] * invs3r[1] + dinvs3r[1][i][j] * dotDBABCB)
                                      * invCosChiCBDA;
                    const double f2 = (fdot[2][i][j] * invs3r[2] + dinvs3r[2][i][j] * dotABCBDB)
                                      * invCosChiDBAC;
                    dtotalchi[i][j] = (f0 + f1 + f2) / 3;
                    fabcd[i][j] += -2 * params.k0 * deltachi * dtotalchi[i][j];
                }
            }
        }

        if (hasAngleAngleTerm)
        {
            const real delxAB = delrReal[0][XX];
            const real delyAB = delrReal[0][YY];
            const real delzAB = delrReal[0][ZZ];
            const real delxBC = delrReal[1][XX];
            const real delyBC = delrReal[1][YY];
            const real delzBC = delrReal[1][ZZ];
            const real delxBD = delrReal[2][XX];
            const real delyBD = delrReal[2][YY];
            const real delzBD = delrReal[2][ZZ];

            const real invRAB  = static_cast<real>(rinvmag[0]);
            const real invRBC  = static_cast<real>(rinvmag[1]);
            const real invRBD  = static_cast<real>(rinvmag[2]);

            const real costhABC = static_cast<real>(costheta[0]);
            const real costhCBD = static_cast<real>(costheta[1]);
            const real costhABD = static_cast<real>(costheta[2]);

            const real thetaABC = std::acos(costhABC);
            const real thetaABD = std::acos(costhABD);
            const real thetaCBD = std::acos(costhCBD);
            const real dthABC   = thetaABC - params.aa_theta0_1;
            const real dthABD   = thetaABD - params.aa_theta0_2;
            const real dthCBD   = thetaCBD - params.aa_theta0_3;

            if constexpr (computeEnergy(flavor))
            {
                vtot += params.aa_k2 * dthABC * dthABD + params.aa_k1 * dthABC * dthCBD
                        + params.aa_k3 * dthABD * dthCBD;
            }

            real dthetadr[3][4][DIM] = { { { 0 } } };

            real sc1 = static_cast<real>(invstheta[0]);
            real t1l = costhABC * invRAB * invRAB;
            real t3l = costhABC * invRBC * invRBC;
            real r12 = invRAB * invRBC;

            dthetadr[0][0][XX] = sc1 * (t1l * delxAB - delxBC * r12);
            dthetadr[0][0][YY] = sc1 * (t1l * delyAB - delyBC * r12);
            dthetadr[0][0][ZZ] = sc1 * (t1l * delzAB - delzBC * r12);
            dthetadr[0][1][XX] = sc1 * (-t1l * delxAB + delxBC * r12 - t3l * delxBC + delxAB * r12);
            dthetadr[0][1][YY] = sc1 * (-t1l * delyAB + delyBC * r12 - t3l * delyBC + delyAB * r12);
            dthetadr[0][1][ZZ] = sc1 * (-t1l * delzAB + delzBC * r12 - t3l * delzBC + delzAB * r12);
            dthetadr[0][2][XX] = sc1 * (t3l * delxBC - delxAB * r12);
            dthetadr[0][2][YY] = sc1 * (t3l * delyBC - delyAB * r12);
            dthetadr[0][2][ZZ] = sc1 * (t3l * delzBC - delzAB * r12);

            sc1 = static_cast<real>(invstheta[1]);
            t1l = costhCBD * invRBC * invRBC;
            t3l = costhCBD * invRBD * invRBD;
            r12 = invRBC * invRBD;

            dthetadr[1][2][XX] = sc1 * (t1l * delxBC - delxBD * r12);
            dthetadr[1][2][YY] = sc1 * (t1l * delyBC - delyBD * r12);
            dthetadr[1][2][ZZ] = sc1 * (t1l * delzBC - delzBD * r12);
            dthetadr[1][1][XX] = sc1 * (-t1l * delxBC + delxBD * r12 - t3l * delxBD + delxBC * r12);
            dthetadr[1][1][YY] = sc1 * (-t1l * delyBC + delyBD * r12 - t3l * delyBD + delyBC * r12);
            dthetadr[1][1][ZZ] = sc1 * (-t1l * delzBC + delzBD * r12 - t3l * delzBD + delzBC * r12);
            dthetadr[1][3][XX] = sc1 * (t3l * delxBD - delxBC * r12);
            dthetadr[1][3][YY] = sc1 * (t3l * delyBD - delyBC * r12);
            dthetadr[1][3][ZZ] = sc1 * (t3l * delzBD - delzBC * r12);

            sc1 = static_cast<real>(invstheta[2]);
            t1l = costhABD * invRAB * invRAB;
            t3l = costhABD * invRBD * invRBD;
            r12 = invRAB * invRBD;

            dthetadr[2][0][XX] = sc1 * (t1l * delxAB - delxBD * r12);
            dthetadr[2][0][YY] = sc1 * (t1l * delyAB - delyBD * r12);
            dthetadr[2][0][ZZ] = sc1 * (t1l * delzAB - delzBD * r12);
            dthetadr[2][1][XX] = sc1 * (-t1l * delxAB + delxBD * r12 - t3l * delxBD + delxAB * r12);
            dthetadr[2][1][YY] = sc1 * (-t1l * delyAB + delyBD * r12 - t3l * delyBD + delyAB * r12);
            dthetadr[2][1][ZZ] = sc1 * (-t1l * delzAB + delzBD * r12 - t3l * delzBD + delzAB * r12);
            dthetadr[2][3][XX] = sc1 * (t3l * delxBD - delxAB * r12);
            dthetadr[2][3][YY] = sc1 * (t3l * delyBD - delyAB * r12);
            dthetadr[2][3][ZZ] = sc1 * (t3l * delzBD - delzAB * r12);

            for (int i = 0; i < 4; i++)
            {
                for (int j = 0; j < DIM; j++)
                {
                    fabcd[i][j] -= params.aa_k1 * (dthABC * dthetadr[1][i][j] + dthCBD * dthetadr[0][i][j])
                                   + params.aa_k2 * (dthABC * dthetadr[2][i][j] + dthABD * dthetadr[0][i][j])
                                   + params.aa_k3 * (dthABD * dthetadr[1][i][j] + dthCBD * dthetadr[2][i][j]);
                }
            }
        }

        if (traceEnabled)
        {
            const int traceAtoms[4] = { ai, aj, ak, al };
            pcffClass2TraceInteraction(
                    "improper_class2", type, traceAtoms, 4, fabcd, global_atom_index);
        }

        for (int m = 0; m < DIM; m++)
        {
            f[ai][m] += static_cast<real>(fabcd[0][m]);
            f[aj][m] += static_cast<real>(fabcd[1][m]);
            f[ak][m] += static_cast<real>(fabcd[2][m]);
            f[al][m] += static_cast<real>(fabcd[3][m]);
        }

        if constexpr (computeVirial(flavor))
        {
            for (int m = 0; m < DIM; m++)
            {
                fshift[t1][m] += static_cast<real>(fabcd[0][m]);
                fshift[c_centralShiftIndex][m] += static_cast<real>(fabcd[1][m]);
                fshift[t2][m] += static_cast<real>(fabcd[2][m]);
                fshift[t3][m] += static_cast<real>(fabcd[3][m]);
            }
        }
    }

    return vtot;
}

} // namespace

PcffClass2SubtermEnergies evaluatePcffClass2SubtermEnergies(const InteractionDefinitions& idef,
                                                            ArrayRef<const RVec>         x,
                                                            const t_pbc*                 pbc,
                                                            int*                         globalAtomIndex)
{
    PcffClass2SubtermEnergies result;
    const rvec*               coordinates = as_rvec_array(x.data());
    (void)globalAtomIndex;

    const InteractionList& bondList = idef.il[InteractionFunction::BondClass2];
    for (int n = 0; n < bondList.size();)
    {
        const int type = bondList.iatoms[n++];
        const int ai   = bondList.iatoms[n++];
        const int aj   = bondList.iatoms[n++];

        rvec dx;
        pcffClass2RvecSub(pbc, coordinates[ai], coordinates[aj], dx);
        const real r   = norm(dx);
        const real dr  = r - idef.iparams[type].bond_class2.r0;
        const real dr2 = dr * dr;
        const real dr3 = dr2 * dr;
        const real dr4 = dr3 * dr;

        result.bondClass2Main += idef.iparams[type].bond_class2.k2 * dr2
                                 + idef.iparams[type].bond_class2.k3 * dr3
                                 + idef.iparams[type].bond_class2.k4 * dr4;
        result.bondClass2Count++;
    }

    const InteractionList& angleList = idef.il[InteractionFunction::AngleClass2];
    for (int n = 0; n < angleList.size();)
    {
        const int type = angleList.iatoms[n++];
        const int ai   = angleList.iatoms[n++];
        const int aj   = angleList.iatoms[n++];
        const int ak   = angleList.iatoms[n++];

        rvec del1;
        rvec del2;
        pcffClass2RvecSub(pbc, coordinates[ai], coordinates[aj], del1);
        pcffClass2RvecSub(pbc, coordinates[ak], coordinates[aj], del2);

        const real r1     = norm(del1);
        const real r2     = norm(del2);
        const real theta  = clampedAcos(iprod(del1, del2) / (r1 * r2));
        const auto& params = idef.iparams[type].angle_class2;
        const real dtheta = theta - params.theta0;
        const real dtheta2 = dtheta * dtheta;
        const real dtheta3 = dtheta2 * dtheta;
        const real dtheta4 = dtheta3 * dtheta;
        const real drBb1   = r1 - params.bb_r1;
        const real drBb2   = r2 - params.bb_r2;
        const real drBa1   = r1 - params.ba_r1;
        const real drBa2   = r2 - params.ba_r2;

        result.angleClass2Main += params.k2 * dtheta2 + params.k3 * dtheta3 + params.k4 * dtheta4;
        result.angleClass2BondBond += params.bb_k * drBb1 * drBb2;
        result.angleClass2BondAngle1 += params.ba_k1 * drBa1 * dtheta;
        result.angleClass2BondAngle2 += params.ba_k2 * drBa2 * dtheta;
        result.angleClass2Count++;
    }

    const InteractionList& dihedralList = idef.il[InteractionFunction::DihedralClass2];
    for (int n = 0; n < dihedralList.size();)
    {
        const int type = dihedralList.iatoms[n++];
        const int ai   = dihedralList.iatoms[n++];
        const int aj   = dihedralList.iatoms[n++];
        const int ak   = dihedralList.iatoms[n++];
        const int al   = dihedralList.iatoms[n++];
        const auto& params = idef.iparams[type].dihedral_class2;

        rvec vb1;
        rvec vb2;
        rvec vb3;
        rvec m;
        rvec nvec;
        int  t1;
        int  t2;
        int  t3;
        const t_pbc* dihedralPbc = pcffClass2RawBondedDeltasRequested() ? nullptr : pbc;
        const real   phi = dih_angle(coordinates[ai],
                                   coordinates[aj],
                                   coordinates[ak],
                                   coordinates[al],
                                   dihedralPbc,
                                   vb1,
                                   vb2,
                                   vb3,
                                   m,
                                   nvec,
                                   &t1,
                                   &t2,
                                   &t3);

        const real r1 = std::sqrt(pcffClass2Dot(vb1, vb1));
        const real r2 = std::sqrt(pcffClass2Dot(vb2, vb2));
        const real r3 = std::sqrt(pcffClass2Dot(vb3, vb3));

        const real costh12 = std::clamp(pcffClass2Dot(vb1, vb2) / (r1 * r2), -1.0_real, 1.0_real);
        const real costh23 = std::clamp((-pcffClass2Dot(vb2, vb3)) / (r2 * r3), -1.0_real, 1.0_real);
        const real theta12 = std::acos(costh12);
        const real theta23 = std::acos(costh23);
        const real cosphi  = std::cos(phi);
        const real cos2phi = std::cos(2.0_real * phi);
        const real cos3phi = std::cos(3.0_real * phi);

        result.dihedralClass2Main += params.k1 * (1.0_real - std::cos(phi - params.phi1))
                                     + params.k2 * (1.0_real - std::cos(2.0_real * phi - params.phi2))
                                     + params.k3 * (1.0_real - std::cos(3.0_real * phi - params.phi3));
        result.dihedralClass2MiddleBondTorsion +=
                (r2 - params.mbt_r0) * (params.mbt_f1 * cosphi + params.mbt_f2 * cos2phi + params.mbt_f3 * cos3phi);
        result.dihedralClass2EndBondTorsion1 +=
                (r1 - params.ebt_r0_1)
                * (params.ebt_f1_1 * cosphi + params.ebt_f2_1 * cos2phi + params.ebt_f3_1 * cos3phi);
        result.dihedralClass2EndBondTorsion2 +=
                (r3 - params.ebt_r0_2)
                * (params.ebt_f1_2 * cosphi + params.ebt_f2_2 * cos2phi + params.ebt_f3_2 * cos3phi);
        result.dihedralClass2AngleTorsion1 +=
                (theta12 - params.at_theta0_1)
                * (params.at_f1_1 * cosphi + params.at_f2_1 * cos2phi + params.at_f3_1 * cos3phi);
        result.dihedralClass2AngleTorsion2 +=
                (theta23 - params.at_theta0_2)
                * (params.at_f1_2 * cosphi + params.at_f2_2 * cos2phi + params.at_f3_2 * cos3phi);
        result.dihedralClass2AngleAngleTorsion +=
                params.aat_k * (theta12 - params.aat_theta0_1) * (theta23 - params.aat_theta0_2) * cosphi;
        result.dihedralClass2BondBond13Torsion +=
                params.bb13t_k * (r1 - params.bb13t_r10) * (r3 - params.bb13t_r30);
        result.dihedralClass2Count++;
    }

    const InteractionList& improperList = idef.il[InteractionFunction::ImproperClass2];
    for (int n = 0; n < improperList.size();)
    {
        const int type = improperList.iatoms[n++];
        const int ai   = improperList.iatoms[n++];
        const int aj   = improperList.iatoms[n++];
        const int ak   = improperList.iatoms[n++];
        const int al   = improperList.iatoms[n++];
        const auto& params = idef.iparams[type].improper_class2;

        rvec delr[3];
        pcffClass2RvecSub(pbc, coordinates[ai], coordinates[aj], delr[0]);
        pcffClass2RvecSub(pbc, coordinates[ak], coordinates[aj], delr[1]);
        pcffClass2RvecSub(pbc, coordinates[al], coordinates[aj], delr[2]);

        real rmag[3];
        for (int i = 0; i < 3; ++i)
        {
            rmag[i] = std::sqrt(pcffClass2Dot(delr[i], delr[i]));
        }

        real costheta[3];
        costheta[0] = std::clamp(pcffClass2Dot(delr[0], delr[1]) / (rmag[0] * rmag[1]), -1.0_real, 1.0_real);
        costheta[1] = std::clamp(pcffClass2Dot(delr[1], delr[2]) / (rmag[1] * rmag[2]), -1.0_real, 1.0_real);
        costheta[2] = std::clamp(pcffClass2Dot(delr[0], delr[2]) / (rmag[0] * rmag[2]), -1.0_real, 1.0_real);

        real theta[3];
        real invstheta[3];
        for (int i = 0; i < 3; ++i)
        {
            theta[i]     = std::acos(costheta[i]);
            invstheta[i] = 1.0_real / std::sin(theta[i]);
        }

        rvec rABxrCB;
        rvec rDBxrAB;
        rvec rCBxrDB;
        pcffClass2Cross(delr[0], delr[1], rABxrCB);
        pcffClass2Cross(delr[2], delr[0], rDBxrAB);
        pcffClass2Cross(delr[1], delr[2], rCBxrDB);

        const real inv3r = 1.0_real / (rmag[0] * rmag[1] * rmag[2]);
        const real chiABCD = std::asin(std::clamp(pcffClass2Dot(rCBxrDB, delr[0]) * invstheta[1] * inv3r,
                                                  -1.0_real,
                                                  1.0_real));
        const real chiCBDA = std::asin(std::clamp(pcffClass2Dot(rDBxrAB, delr[1]) * invstheta[2] * inv3r,
                                                  -1.0_real,
                                                  1.0_real));
        const real chiDBAC = std::asin(std::clamp(pcffClass2Dot(rABxrCB, delr[2]) * invstheta[0] * inv3r,
                                                  -1.0_real,
                                                  1.0_real));
        const real chi = (chiABCD + chiCBDA + chiDBAC) / 3.0_real;

        if (params.k0 != 0)
        {
            const real dchi = chi - params.chi0;
            result.improperClass2Main += params.k0 * dchi * dchi;
        }

        const real dthABC = theta[0] - params.aa_theta0_1;
        const real dthCBD = theta[1] - params.aa_theta0_3;
        const real dthABD = theta[2] - params.aa_theta0_2;
        result.improperClass2AngleAngle1 += params.aa_k1 * dthABC * dthCBD;
        result.improperClass2AngleAngle2 += params.aa_k2 * dthABC * dthABD;
        result.improperClass2AngleAngle3 += params.aa_k3 * dthABD * dthCBD;
        result.improperClass2Count++;
    }

    return result;
}

namespace
{

template<BondedKernelFlavor flavor>
real idihs(int             nbonds,
           const t_iatom   forceatoms[],
           const t_iparams forceparams[],
           const rvec      x[],
           rvec4           f[],
           rvec            fshift[],
           const t_pbc*    pbc,
           real            lambda,
           real*           dvdlambda,
           gmx::ArrayRef<const real> /*charge*/,
           t_fcdata gmx_unused*     fcd,
           t_disresdata gmx_unused* disresdata,
           t_oriresdata gmx_unused* oriresdata,
           int gmx_unused*          global_atom_index)
{
    int  i, type, ai, aj, ak, al;
    int  t1, t2, t3;
    real phi, phi0, dphi0, ddphi, vtot;
    rvec r_ij, r_kj, r_kl, m, n;
    real L1, kk, dp, dp2, kA, kB, pA, pB, dvdl_term;

    L1        = 1.0 - lambda;
    dvdl_term = 0;
    vtot      = 0.0;
    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];
        ak   = forceatoms[i++];
        al   = forceatoms[i++];

        phi = dih_angle(x[ai], x[aj], x[ak], x[al], pbc, r_ij, r_kj, r_kl, m, n, &t1, &t2, &t3); /*  84		*/

        /* phi can jump if phi0 is close to Pi/-Pi, which will cause huge
         * force changes if we just apply a normal harmonic.
         * Instead, we first calculate phi-phi0 and take it modulo (-Pi,Pi).
         * This means we will never have the periodicity problem, unless
         * the dihedral is Pi away from phiO, which is very unlikely due to
         * the potential.
         */
        kA = forceparams[type].harmonic.krA;
        kB = forceparams[type].harmonic.krB;
        pA = forceparams[type].harmonic.rA;
        pB = forceparams[type].harmonic.rB;

        kk    = L1 * kA + lambda * kB;
        phi0  = (L1 * pA + lambda * pB) * gmx::c_deg2Rad;
        dphi0 = (pB - pA) * gmx::c_deg2Rad;

        dp  = phi - phi0;
        dp  = makePeriodic(dp, static_cast<real>(2 * M_PI));
        dp2 = dp * dp;

        vtot += 0.5 * kk * dp2;
        ddphi = -kk * dp;

        dvdl_term += 0.5 * (kB - kA) * dp2 - kk * dphi0 * dp;

        do_dih_fup<flavor>(ai, aj, ak, al, -ddphi, r_ij, r_kj, r_kl, m, n, f, fshift, pbc, x, t1, t2, t3); /* 112		*/
        /* 218 TOTAL	*/
    }

    *dvdlambda += dvdl_term;
    return vtot;
}

/*! \brief Computes angle restraints of two different types */
template<BondedKernelFlavor flavor>
real low_angres(int             nbonds,
                const t_iatom   forceatoms[],
                const t_iparams forceparams[],
                const rvec      x[],
                rvec4           f[],
                rvec            fshift[],
                const t_pbc*    pbc,
                real            lambda,
                real*           dvdlambda,
                gmx_bool        bZAxis)
{
    int  i, m, type, ai, aj, ak, al;
    int  t1, t2;
    real phi, cos_phi, cos_phi2, vid, vtot, dVdphi;
    rvec r_ij, r_kl, f_i, f_k = { 0, 0, 0 };
    real st, sth, nrij2, nrkl2, c, cij, ckl;

    t2 = 0; /* avoid warning with gcc-3.3. It is never used uninitialized */

    vtot = 0.0;
    ak = al = 0; /* to avoid warnings */
    for (i = 0; i < nbonds;)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];
        t1   = pbc_rvec_sub(pbc, x[aj], x[ai], r_ij); /*  3		*/
        if (!bZAxis)
        {
            ak = forceatoms[i++];
            al = forceatoms[i++];
            t2 = pbc_rvec_sub(pbc, x[al], x[ak], r_kl); /*  3		*/
        }
        else
        {
            r_kl[XX] = 0;
            r_kl[YY] = 0;
            r_kl[ZZ] = 1;
        }

        cos_phi = cos_angle(r_ij, r_kl); /* 25		*/
        phi     = std::acos(cos_phi);    /* 10           */

        *dvdlambda += dopdihs_min(forceparams[type].pdihs.cpA,
                                  forceparams[type].pdihs.cpB,
                                  forceparams[type].pdihs.phiA,
                                  forceparams[type].pdihs.phiB,
                                  forceparams[type].pdihs.mult,
                                  phi,
                                  lambda,
                                  &vid,
                                  &dVdphi); /*  40 */

        vtot += vid;

        cos_phi2 = gmx::square(cos_phi); /*   1		*/
        if (cos_phi2 < 1)
        {
            st    = -dVdphi * gmx::invsqrt(1 - cos_phi2); /*  12		*/
            sth   = st * cos_phi;                         /*   1		*/
            nrij2 = iprod(r_ij, r_ij);                    /*   5		*/
            nrkl2 = iprod(r_kl, r_kl);                    /*   5          */

            c   = st * gmx::invsqrt(nrij2 * nrkl2); /*  11		*/
            cij = sth / nrij2;                      /*  10		*/
            ckl = sth / nrkl2;                      /*  10		*/

            for (m = 0; m < DIM; m++) /*  18+18       */
            {
                f_i[m] = (c * r_kl[m] - cij * r_ij[m]);
                f[ai][m] += f_i[m];
                f[aj][m] -= f_i[m];
                if (!bZAxis)
                {
                    f_k[m] = (c * r_ij[m] - ckl * r_kl[m]);
                    f[ak][m] += f_k[m];
                    f[al][m] -= f_k[m];
                }
            }

            if constexpr (computeVirial(flavor))
            {
                rvec_inc(fshift[t1], f_i);
                rvec_dec(fshift[c_centralShiftIndex], f_i);
                if (!bZAxis)
                {
                    rvec_inc(fshift[t2], f_k);
                    rvec_dec(fshift[c_centralShiftIndex], f_k);
                }
            }
        }
    }

    return vtot; /*  184 / 157 (bZAxis)  total  */
}

template<BondedKernelFlavor flavor>
real angres(int             nbonds,
            const t_iatom   forceatoms[],
            const t_iparams forceparams[],
            const rvec      x[],
            rvec4           f[],
            rvec            fshift[],
            const t_pbc*    pbc,
            real            lambda,
            real*           dvdlambda,
            gmx::ArrayRef<const real> /*charge*/,
            t_fcdata gmx_unused*     fcd,
            t_disresdata gmx_unused* disresdata,
            t_oriresdata gmx_unused* oriresdata,
            int gmx_unused*          global_atom_index)
{
    return low_angres<flavor>(nbonds, forceatoms, forceparams, x, f, fshift, pbc, lambda, dvdlambda, FALSE);
}

template<BondedKernelFlavor flavor>
real angresz(int             nbonds,
             const t_iatom   forceatoms[],
             const t_iparams forceparams[],
             const rvec      x[],
             rvec4           f[],
             rvec            fshift[],
             const t_pbc*    pbc,
             real            lambda,
             real*           dvdlambda,
             gmx::ArrayRef<const real> /*charge*/,
             t_fcdata gmx_unused*     fcd,
             t_disresdata gmx_unused* disresdata,
             t_oriresdata gmx_unused* oriresdata,
             int gmx_unused*          global_atom_index)
{
    return low_angres<flavor>(nbonds, forceatoms, forceparams, x, f, fshift, pbc, lambda, dvdlambda, TRUE);
}

template<BondedKernelFlavor flavor>
real dihres(int             nbonds,
            const t_iatom   forceatoms[],
            const t_iparams forceparams[],
            const rvec      x[],
            rvec4           f[],
            rvec            fshift[],
            const t_pbc*    pbc,
            real            lambda,
            real*           dvdlambda,
            gmx::ArrayRef<const real> /*charge*/,
            t_fcdata gmx_unused*     fcd,
            t_disresdata gmx_unused* disresdata,
            t_oriresdata gmx_unused* oriresdata,
            int gmx_unused*          global_atom_index)
{
    real vtot = 0;
    int  ai, aj, ak, al, i, type, t1, t2, t3;
    real phi0A, phi0B, dphiA, dphiB, kfacA, kfacB, phi0, dphi, kfac;
    real phi, ddphi, ddp, ddp2, dp, d2r, L1;
    rvec r_ij, r_kj, r_kl, m, n;

    L1 = 1.0 - lambda;

    d2r = gmx::c_deg2Rad;

    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];
        ak   = forceatoms[i++];
        al   = forceatoms[i++];

        phi0A = forceparams[type].dihres.phiA * d2r;
        dphiA = forceparams[type].dihres.dphiA * d2r;
        kfacA = forceparams[type].dihres.kfacA;

        phi0B = forceparams[type].dihres.phiB * d2r;
        dphiB = forceparams[type].dihres.dphiB * d2r;
        kfacB = forceparams[type].dihres.kfacB;

        phi0 = L1 * phi0A + lambda * phi0B;
        dphi = L1 * dphiA + lambda * dphiB;
        kfac = L1 * kfacA + lambda * kfacB;

        phi = dih_angle(x[ai], x[aj], x[ak], x[al], pbc, r_ij, r_kj, r_kl, m, n, &t1, &t2, &t3);
        /* 84 flops */

        /* phi can jump if phi0 is close to Pi/-Pi, which will cause huge
         * force changes if we just apply a normal harmonic.
         * Instead, we first calculate phi-phi0 and take it modulo (-Pi,Pi).
         * This means we will never have the periodicity problem, unless
         * the dihedral is Pi away from phiO, which is very unlikely due to
         * the potential.
         */
        dp = phi - phi0;
        dp = makePeriodic(dp, static_cast<real>(2 * M_PI));
        if (dp > dphi)
        {
            ddp = dp - dphi;
        }
        else if (dp < -dphi)
        {
            ddp = dp + dphi;
        }
        else
        {
            ddp = 0;
        }

        if (ddp != 0.0)
        {
            ddp2 = ddp * ddp;
            vtot += 0.5 * kfac * ddp2;
            ddphi = kfac * ddp;

            *dvdlambda += 0.5 * (kfacB - kfacA) * ddp2;
            /* lambda dependence from changing restraint distances */
            if (ddp > 0)
            {
                *dvdlambda -= kfac * ddp * ((dphiB - dphiA) + (phi0B - phi0A));
            }
            else if (ddp < 0)
            {
                *dvdlambda += kfac * ddp * ((dphiB - dphiA) - (phi0B - phi0A));
            }
            do_dih_fup<flavor>(
                    ai, aj, ak, al, ddphi, r_ij, r_kj, r_kl, m, n, f, fshift, pbc, x, t1, t2, t3); /* 112		*/
        }
    }
    return vtot;
}


real unimplemented(int gmx_unused             nbonds,
                   const t_iatom gmx_unused   forceatoms[],
                   const t_iparams gmx_unused forceparams[],
                   const rvec gmx_unused      x[],
                   rvec4 gmx_unused           f[],
                   rvec gmx_unused            fshift[],
                   const t_pbc gmx_unused*    pbc,
                   real gmx_unused            lambda,
                   real gmx_unused*           dvdlambda,
                   gmx::ArrayRef<const real> /*charge*/,
                   t_fcdata gmx_unused*     fcd,
                   t_disresdata gmx_unused* disresdata,
                   t_oriresdata gmx_unused* oriresdata,
                   int gmx_unused*          global_atom_index)
{
    gmx_impl("*** you are using a not implemented function");
}

template<BondedKernelFlavor flavor>
real restrangles(int              nbonds,
                 const t_iatom    forceatoms[],
                 const t_iparams  forceparams[],
                 const rvec       x[],
                 rvec4            f[],
                 rvec             fshift[],
                 const t_pbc*     pbc,
                 real gmx_unused  lambda,
                 real gmx_unused* dvdlambda,
                 gmx::ArrayRef<const real> /*charge*/,
                 t_fcdata gmx_unused*     fcd,
                 t_disresdata gmx_unused* disresdata,
                 t_oriresdata gmx_unused* oriresdata,
                 int gmx_unused*          global_atom_index)
{
    int    i, d, ai, aj, ak, type, m;
    int    t1, t2;
    real   v, vtot;
    rvec   f_i, f_j, f_k;
    double prefactor, ratio_ante, ratio_post;
    rvec   delta_ante, delta_post, vec_temp;

    vtot = 0.0;
    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];
        ak   = forceatoms[i++];

        t1 = pbc_rvec_sub(pbc, x[ai], x[aj], vec_temp);
        pbc_rvec_sub(pbc, x[aj], x[ai], delta_ante);
        t2 = pbc_rvec_sub(pbc, x[ak], x[aj], delta_post);


        /* This function computes factors needed for restricted angle potential.
         * The restricted angle potential is used in coarse-grained simulations to avoid singularities
         * when three particles align and the dihedral angle and dihedral potential
         * cannot be calculated. This potential is calculated using the formula:
           real restrangles(int nbonds,
            const t_iatom forceatoms[],const t_iparams forceparams[],
            const rvec x[],rvec4 f[],rvec fshift[],
            const t_pbc *pbc,
            real gmx_unused lambda,real gmx_unused *dvdlambda,
            const t_mdatoms gmx_unused *md,t_fcdata gmx_unused *fcd,
            int gmx_unused *global_atom_index)
           {
           int  i, d, ai, aj, ak, type, m;
           int t1, t2;
           rvec r_ij,r_kj;
           real v, vtot;
           rvec f_i, f_j, f_k;
           real prefactor, ratio_ante, ratio_post;
           rvec delta_ante, delta_post, vec_temp;

           vtot = 0.0;
           for(i=0; (i<nbonds); )
           {
           type = forceatoms[i++];
           ai   = forceatoms[i++];
           aj   = forceatoms[i++];
           ak   = forceatoms[i++];

         * \f[V_{\rm ReB}(\theta_i) = \frac{1}{2} k_{\theta} \frac{(\cos\theta_i - \cos\theta_0)^2}
         * {\sin^2\theta_i}\f] ({eq:ReB} and ref \cite{MonicaGoga2013} from the manual).
         * For more explanations see comments file "restcbt.h". */

        compute_factors_restangles(
                type, forceparams, delta_ante, delta_post, &prefactor, &ratio_ante, &ratio_post, &v);

        /*   Forces are computed per component */
        for (d = 0; d < DIM; d++)
        {
            f_i[d] = prefactor * (ratio_ante * delta_ante[d] - delta_post[d]);
            f_j[d] = prefactor
                     * ((ratio_post + 1.0) * delta_post[d] - (ratio_ante + 1.0) * delta_ante[d]);
            f_k[d] = prefactor * (delta_ante[d] - ratio_post * delta_post[d]);
        }

        /*   Computation of potential energy   */

        vtot += v;

        /*   Update forces */

        for (m = 0; (m < DIM); m++)
        {
            f[ai][m] += f_i[m];
            f[aj][m] += f_j[m];
            f[ak][m] += f_k[m];
        }

        if constexpr (computeVirial(flavor))
        {
            rvec_inc(fshift[t1], f_i);
            rvec_inc(fshift[c_centralShiftIndex], f_j);
            rvec_inc(fshift[t2], f_k);
        }
    }
    return vtot;
}


template<BondedKernelFlavor flavor>
real restrdihs(int              nbonds,
               const t_iatom    forceatoms[],
               const t_iparams  forceparams[],
               const rvec       x[],
               rvec4            f[],
               rvec             fshift[],
               const t_pbc*     pbc,
               real gmx_unused  lambda,
               real gmx_unused* dvlambda,
               gmx::ArrayRef<const real> /*charge*/,
               t_fcdata gmx_unused*     fcd,
               t_disresdata gmx_unused* disresdata,
               t_oriresdata gmx_unused* oriresdata,
               int gmx_unused*          global_atom_index)
{
    int  i, d, type, ai, aj, ak, al;
    rvec f_i, f_j, f_k, f_l;
    rvec dx_jl;
    int  t1, t2, t3;
    real v, vtot;
    rvec delta_ante, delta_crnt, delta_post, vec_temp;
    real factor_phi_ai_ante, factor_phi_ai_crnt, factor_phi_ai_post;
    real factor_phi_aj_ante, factor_phi_aj_crnt, factor_phi_aj_post;
    real factor_phi_ak_ante, factor_phi_ak_crnt, factor_phi_ak_post;
    real factor_phi_al_ante, factor_phi_al_crnt, factor_phi_al_post;
    real prefactor_phi;


    vtot = 0.0;
    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];
        ak   = forceatoms[i++];
        al   = forceatoms[i++];

        t1 = pbc_rvec_sub(pbc, x[ai], x[aj], vec_temp);
        pbc_rvec_sub(pbc, x[aj], x[ai], delta_ante);
        t2 = pbc_rvec_sub(pbc, x[ak], x[aj], delta_crnt);
        pbc_rvec_sub(pbc, x[ak], x[al], vec_temp);
        pbc_rvec_sub(pbc, x[al], x[ak], delta_post);

        /* This function computes factors needed for restricted angle potential.
         * The restricted angle potential is used in coarse-grained simulations to avoid singularities
         * when three particles align and the dihedral angle and dihedral potential cannot be calculated.
         * This potential is calculated using the formula:
         * \f[V_{\rm ReB}(\theta_i) = \frac{1}{2} k_{\theta}
         * \frac{(\cos\theta_i - \cos\theta_0)^2}{\sin^2\theta_i}\f]
         * ({eq:ReB} and ref \cite{MonicaGoga2013} from the manual).
         * For more explanations see comments file "restcbt.h" */

        compute_factors_restrdihs(type,
                                  forceparams,
                                  delta_ante,
                                  delta_crnt,
                                  delta_post,
                                  &factor_phi_ai_ante,
                                  &factor_phi_ai_crnt,
                                  &factor_phi_ai_post,
                                  &factor_phi_aj_ante,
                                  &factor_phi_aj_crnt,
                                  &factor_phi_aj_post,
                                  &factor_phi_ak_ante,
                                  &factor_phi_ak_crnt,
                                  &factor_phi_ak_post,
                                  &factor_phi_al_ante,
                                  &factor_phi_al_crnt,
                                  &factor_phi_al_post,
                                  &prefactor_phi,
                                  &v);


        /*      Computation of forces per component */
        for (d = 0; d < DIM; d++)
        {
            f_i[d] = prefactor_phi
                     * (factor_phi_ai_ante * delta_ante[d] + factor_phi_ai_crnt * delta_crnt[d]
                        + factor_phi_ai_post * delta_post[d]);
            f_j[d] = prefactor_phi
                     * (factor_phi_aj_ante * delta_ante[d] + factor_phi_aj_crnt * delta_crnt[d]
                        + factor_phi_aj_post * delta_post[d]);
            f_k[d] = prefactor_phi
                     * (factor_phi_ak_ante * delta_ante[d] + factor_phi_ak_crnt * delta_crnt[d]
                        + factor_phi_ak_post * delta_post[d]);
            f_l[d] = prefactor_phi
                     * (factor_phi_al_ante * delta_ante[d] + factor_phi_al_crnt * delta_crnt[d]
                        + factor_phi_al_post * delta_post[d]);
        }
        /*      Computation of the energy */

        vtot += v;


        /*    Updating the forces */

        rvec_inc(f[ai], f_i);
        rvec_inc(f[aj], f_j);
        rvec_inc(f[ak], f_k);
        rvec_inc(f[al], f_l);

        if constexpr (computeVirial(flavor))
        {
            if (pbc)
            {
                t3 = pbc_rvec_sub(pbc, x[al], x[aj], dx_jl);
            }
            else
            {
                t3 = c_centralShiftIndex;
            }

            rvec_inc(fshift[t1], f_i);
            rvec_inc(fshift[c_centralShiftIndex], f_j);
            rvec_inc(fshift[t2], f_k);
            rvec_inc(fshift[t3], f_l);
        }
    }

    return vtot;
}


template<BondedKernelFlavor flavor>
real cbtdihs(int              nbonds,
             const t_iatom    forceatoms[],
             const t_iparams  forceparams[],
             const rvec       x[],
             rvec4            f[],
             rvec             fshift[],
             const t_pbc*     pbc,
             real gmx_unused  lambda,
             real gmx_unused* dvdlambda,
             gmx::ArrayRef<const real> /*charge*/,
             t_fcdata gmx_unused*     fcd,
             t_disresdata gmx_unused* disresdata,
             t_oriresdata gmx_unused* oriresdata,
             int gmx_unused*          global_atom_index)
{
    int  type, ai, aj, ak, al, i, d;
    int  t1, t2, t3;
    real v, vtot;
    rvec vec_temp;
    rvec f_i, f_j, f_k, f_l;
    rvec dx_jl;
    rvec delta_ante, delta_crnt, delta_post;
    rvec f_phi_ai, f_phi_aj, f_phi_ak, f_phi_al;
    rvec f_theta_ante_ai, f_theta_ante_aj, f_theta_ante_ak;
    rvec f_theta_post_aj, f_theta_post_ak, f_theta_post_al;


    vtot = 0.0;
    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];
        ak   = forceatoms[i++];
        al   = forceatoms[i++];


        t1 = pbc_rvec_sub(pbc, x[ai], x[aj], vec_temp);
        pbc_rvec_sub(pbc, x[aj], x[ai], delta_ante);
        t2 = pbc_rvec_sub(pbc, x[ak], x[aj], vec_temp);
        pbc_rvec_sub(pbc, x[ak], x[aj], delta_crnt);
        pbc_rvec_sub(pbc, x[ak], x[al], vec_temp);
        pbc_rvec_sub(pbc, x[al], x[ak], delta_post);

        /* \brief Compute factors for CBT potential
         * The combined bending-torsion potential goes to zero in a very smooth manner, eliminating the numerical
         * instabilities, when three coarse-grained particles align and the dihedral angle and standard
         * dihedral potentials cannot be calculated. The CBT potential is calculated using the formula:
         * \f[V_{\rm CBT}(\theta_{i-1}, \theta_i, \phi_i) = k_{\phi} \sin^3\theta_{i-1} \sin^3\theta_{i}
         * \sum_{n=0}^4 { a_n \cos^n\phi_i}\f] ({eq:CBT} and ref \cite{MonicaGoga2013} from the manual).
         * It contains in its expression not only the dihedral angle \f$\phi\f$
         * but also \f[\theta_{i-1}\f] (theta_ante bellow) and \f[\theta_{i}\f] (theta_post bellow)
         * --- the adjacent bending angles.
         * For more explanations see comments file "restcbt.h". */

        compute_factors_cbtdihs(type,
                                forceparams,
                                delta_ante,
                                delta_crnt,
                                delta_post,
                                f_phi_ai,
                                f_phi_aj,
                                f_phi_ak,
                                f_phi_al,
                                f_theta_ante_ai,
                                f_theta_ante_aj,
                                f_theta_ante_ak,
                                f_theta_post_aj,
                                f_theta_post_ak,
                                f_theta_post_al,
                                &v);


        /*      Acumulate the resuts per beads */
        for (d = 0; d < DIM; d++)
        {
            f_i[d] = f_phi_ai[d] + f_theta_ante_ai[d];
            f_j[d] = f_phi_aj[d] + f_theta_ante_aj[d] + f_theta_post_aj[d];
            f_k[d] = f_phi_ak[d] + f_theta_ante_ak[d] + f_theta_post_ak[d];
            f_l[d] = f_phi_al[d] + f_theta_post_al[d];
        }

        /*      Compute the potential energy */

        vtot += v;


        /*  Updating the forces */
        rvec_inc(f[ai], f_i);
        rvec_inc(f[aj], f_j);
        rvec_inc(f[ak], f_k);
        rvec_inc(f[al], f_l);


        if constexpr (computeVirial(flavor))
        {
            if (pbc)
            {
                t3 = pbc_rvec_sub(pbc, x[al], x[aj], dx_jl);
            }
            else
            {
                t3 = c_centralShiftIndex;
            }

            rvec_inc(fshift[t1], f_i);
            rvec_inc(fshift[c_centralShiftIndex], f_j);
            rvec_inc(fshift[t2], f_k);
            rvec_inc(fshift[t3], f_l);
        }
    }

    return vtot;
}

template<BondedKernelFlavor flavor>
std::enable_if_t<flavor != BondedKernelFlavor::ForcesSimdWhenAvailable || !GMX_SIMD_HAVE_REAL, real>
rbdihs(int             nbonds,
       const t_iatom   forceatoms[],
       const t_iparams forceparams[],
       const rvec      x[],
       rvec4           f[],
       rvec            fshift[],
       const t_pbc*    pbc,
       real            lambda,
       real*           dvdlambda,
       gmx::ArrayRef<const real> /*charge*/,
       t_fcdata gmx_unused*     fcd,
       t_disresdata gmx_unused* disresdata,
       t_oriresdata gmx_unused* oriresdata,
       int gmx_unused*          global_atom_index)
{
    const real c0 = 0.0, c1 = 1.0, c2 = 2.0, c3 = 3.0, c4 = 4.0, c5 = 5.0;
    int        type, ai, aj, ak, al, i, j;
    int        t1, t2, t3;
    rvec       r_ij, r_kj, r_kl, m, n;
    real       parmA[NR_RBDIHS];
    real       parmB[NR_RBDIHS];
    real       parm[NR_RBDIHS];
    real       cos_phi, phi, rbp, rbpBA;
    real       v, ddphi, sin_phi;
    real       cosfac, vtot;
    real       L1        = 1.0 - lambda;
    real       dvdl_term = 0;

    vtot = 0.0;
    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];
        ak   = forceatoms[i++];
        al   = forceatoms[i++];

        phi = dih_angle(x[ai], x[aj], x[ak], x[al], pbc, r_ij, r_kj, r_kl, m, n, &t1, &t2, &t3); /*  84		*/

        /* Change to polymer convention */
        if (phi < c0)
        {
            phi += M_PI;
        }
        else
        {
            phi -= M_PI; /*   1		*/
        }
        cos_phi = std::cos(phi);
        /* Beware of accuracy loss, cannot use 1-sqrt(cos^2) ! */
        sin_phi = std::sin(phi);

        for (j = 0; (j < NR_RBDIHS); j++)
        {
            parmA[j] = forceparams[type].rbdihs.rbcA[j];
            parmB[j] = forceparams[type].rbdihs.rbcB[j];
            parm[j]  = L1 * parmA[j] + lambda * parmB[j];
        }
        /* Calculate cosine powers */
        /* Calculate the energy */
        /* Calculate the derivative */

        v = parm[0];
        dvdl_term += (parmB[0] - parmA[0]);
        ddphi  = c0;
        cosfac = c1;

        rbp   = parm[1];
        rbpBA = parmB[1] - parmA[1];
        ddphi += rbp * cosfac;
        cosfac *= cos_phi;
        v += cosfac * rbp;
        dvdl_term += cosfac * rbpBA;
        rbp   = parm[2];
        rbpBA = parmB[2] - parmA[2];
        ddphi += c2 * rbp * cosfac;
        cosfac *= cos_phi;
        v += cosfac * rbp;
        dvdl_term += cosfac * rbpBA;
        rbp   = parm[3];
        rbpBA = parmB[3] - parmA[3];
        ddphi += c3 * rbp * cosfac;
        cosfac *= cos_phi;
        v += cosfac * rbp;
        dvdl_term += cosfac * rbpBA;
        rbp   = parm[4];
        rbpBA = parmB[4] - parmA[4];
        ddphi += c4 * rbp * cosfac;
        cosfac *= cos_phi;
        v += cosfac * rbp;
        dvdl_term += cosfac * rbpBA;
        rbp   = parm[5];
        rbpBA = parmB[5] - parmA[5];
        ddphi += c5 * rbp * cosfac;
        cosfac *= cos_phi;
        v += cosfac * rbp;
        dvdl_term += cosfac * rbpBA;

        ddphi = -ddphi * sin_phi; /*  11		*/

        do_dih_fup<flavor>(ai, aj, ak, al, ddphi, r_ij, r_kj, r_kl, m, n, f, fshift, pbc, x, t1, t2, t3); /* 112		*/
        vtot += v;
    }
    *dvdlambda += dvdl_term;

    return vtot;
}

//! \endcond

/*! \brief Mysterious undocumented function */
int cmap_setup_grid_index(int ip, int gridExtent, int* ipm1, int* ipp1, int* ipp2)
{
    int im1, ip1, ip2;

    if (ip < 0)
    {
        ip = ip + gridExtent - 1;
    }
    else if (ip > gridExtent)
    {
        ip = ip - gridExtent - 1;
    }

    im1 = ip - 1;
    ip1 = ip + 1;
    ip2 = ip + 2;

    if (ip == 0)
    {
        im1 = gridExtent - 1;
    }
    else if (ip == gridExtent - 2)
    {
        ip2 = 0;
    }
    else if (ip == gridExtent - 1)
    {
        ip1 = 0;
        ip2 = 1;
    }

    *ipm1 = im1;
    *ipp1 = ip1;
    *ipp2 = ip2;

    return ip;
}

using CmapForceStructure = std::array<real, 4>;

gmx::RVec processCmapForceComponent(const gmx::RVec a,
                                    const gmx::RVec b,
                                    const real      df,
                                    const real      gaa,
                                    const real      fga,
                                    const real      gbb,
                                    const real      hgb,
                                    const int       dim)
{
    gmx::RVec result; // mapping XX <-> f, YY <-> g, ZZ <-> h
    result[XX] = gaa * a[dim];
    result[YY] = fga * a[dim] - hgb * b[dim];
    result[ZZ] = gbb * b[dim];
    return result * df;
}

CmapForceStructure applyCmapForceComponent(const gmx::RVec forceComponent)
{
    // forceComponent mapping is XX <-> f, YY <-> g, ZZ <-> h
    CmapForceStructure forces;
    forces[0] = forceComponent[XX];
    forces[1] = -forceComponent[XX] - forceComponent[YY];
    forces[2] = forceComponent[ZZ] + forceComponent[YY];
    forces[3] = -forceComponent[ZZ];
    return forces;
}

void accumulateCmapForces(const rvec      x[],
                          rvec4           f[],
                          rvec            fshift[],
                          const t_pbc*    pbc,
                          const gmx::RVec r_ij,
                          const gmx::RVec r_kj,
                          const gmx::RVec r_kl,
                          const gmx::RVec a,
                          const gmx::RVec b,
                          gmx::RVec       h,
                          const real      ra2r,
                          const real      rb2r,
                          const real      rgr,
                          const real      rg,
                          const int       ai,
                          const int       aj,
                          const int       ak,
                          const int       al,
                          const real      df,
                          const int       t1,
                          const int       t2)
{
    const real fg  = iprod(r_ij, r_kj);
    const real hg  = iprod(r_kl, r_kj);
    const real fga = fg * ra2r * rgr;
    const real hgb = hg * rb2r * rgr;
    const real gaa = -ra2r * rg;
    const real gbb = rb2r * rg;

    gmx::RVec f_i, f_j, f_k, f_l;
    for (int i = 0; i < DIM; i++)
    {
        CmapForceStructure forces =
                applyCmapForceComponent(processCmapForceComponent(a, b, df, gaa, fga, gbb, hgb, i));
        f_i[i] = forces[0];
        f_j[i] = forces[1];
        f_k[i] = forces[2];
        f_l[i] = forces[3];
    }
    rvec_inc(f[ai], f_i);
    rvec_inc(f[aj], f_j);
    rvec_inc(f[ak], f_k);
    rvec_inc(f[al], f_l);

    /* Shift forces */
    if (fshift != nullptr)
    {
        const int t3 = pbc ? pbc_rvec_sub(pbc, x[al], x[aj], h) : c_centralShiftIndex;
        rvec_inc(fshift[t1], f_i);
        rvec_inc(fshift[c_centralShiftIndex], f_j);
        rvec_inc(fshift[t2], f_k);
        rvec_inc(fshift[t3], f_l);
    }
}


} // namespace

real cmap_dihs(int                 nbonds,
               const t_iatom       forceatoms[],
               const t_iparams     forceparams[],
               const gmx_cmap_t*   cmap_grid,
               const rvec          x[],
               rvec4               f[],
               rvec                fshift[],
               const struct t_pbc* pbc,
               real gmx_unused     lambda,
               real gmx_unused*    dvdlambda,
               gmx::ArrayRef<const real> /*charge*/,
               t_fcdata gmx_unused*     fcd,
               t_disresdata gmx_unused* disresdata,
               t_oriresdata gmx_unused* oriresdata,
               int gmx_unused*          global_atom_index)
{
    int t11, t21, t31, t12, t22, t32;
    int ip1m1, ip1p1, ip1p2;
    int ip2m1, ip2p1, ip2p2;
    int l1, l2, l3;

    real ty[4], ty1[4], ty2[4], ty12[4], tx[16];

    rvec r1_ij, r1_kj, r1_kl, m1, n1;
    rvec r2_ij, r2_kj, r2_kl, m2, n2;

    int loop_index[4][4] = { { 0, 4, 8, 12 }, { 1, 5, 9, 13 }, { 2, 6, 10, 14 }, { 3, 7, 11, 15 } };

    /* Total CMAP energy */
    real vtot = 0;

    for (int n = 0; n < nbonds;)
    {
        /* Five atoms are involved in the two torsions */
        const int type = forceatoms[n++];
        const int ai   = forceatoms[n++];
        const int aj   = forceatoms[n++];
        const int ak   = forceatoms[n++];
        const int al   = forceatoms[n++];
        const int am   = forceatoms[n++];

        /* Which CMAP type is this */
        const int                 cmapA = forceparams[type].cmap.cmapA;
        gmx::ArrayRef<const real> cmapd = cmap_grid->cmapdata[cmapA].cmap;

        /* First torsion */
        const int a1i = ai;
        const int a1j = aj;
        const int a1k = ak;
        const int a1l = al;

        real phi1 = dih_angle(
                x[a1i], x[a1j], x[a1k], x[a1l], pbc, r1_ij, r1_kj, r1_kl, m1, n1, &t11, &t21, &t31); /* 84 */

        const real cos_phi1 = std::cos(phi1);

        gmx::RVec a1, b1, h1;
        cprod(r1_ij, r1_kj, a1); /* 9 */
        cprod(r1_kl, r1_kj, b1); /* 9 */

        pbc_rvec_sub(pbc, x[a1l], x[a1k], h1);

        const real ra21 = iprod(a1, a1);       /* 5 */
        const real rb21 = iprod(b1, b1);       /* 5 */
        const real rg21 = iprod(r1_kj, r1_kj); /* 5 */
        const real rg1  = std::sqrt(rg21);

        const real rgr1  = 1.0 / rg1;
        const real ra2r1 = 1.0 / ra21;
        const real rb2r1 = 1.0 / rb21;
        const real rabr1 = std::sqrt(ra2r1 * rb2r1);

        const real sin_phi1 = rg1 * rabr1 * iprod(a1, h1) * (-1);

        if (cos_phi1 < -0.5 || cos_phi1 > 0.5)
        {
            phi1 = std::asin(sin_phi1);

            if (cos_phi1 < 0)
            {
                if (phi1 > 0)
                {
                    phi1 = M_PI - phi1;
                }
                else
                {
                    phi1 = -M_PI - phi1;
                }
            }
        }
        else
        {
            phi1 = std::acos(cos_phi1);

            if (sin_phi1 < 0)
            {
                phi1 = -phi1;
            }
        }

        real xphi1 = phi1 + M_PI; /* 1 */

        /* Second torsion */
        const int a2i = aj;
        const int a2j = ak;
        const int a2k = al;
        const int a2l = am;

        real phi2 = dih_angle(
                x[a2i], x[a2j], x[a2k], x[a2l], pbc, r2_ij, r2_kj, r2_kl, m2, n2, &t12, &t22, &t32); /* 84 */

        const real cos_phi2 = std::cos(phi2);

        gmx::RVec a2, b2, h2;
        cprod(r2_ij, r2_kj, a2); /* 9 */
        cprod(r2_kl, r2_kj, b2); /* 9 */

        pbc_rvec_sub(pbc, x[a2l], x[a2k], h2);

        const real ra22 = iprod(a2, a2);       /* 5 */
        const real rb22 = iprod(b2, b2);       /* 5 */
        const real rg22 = iprod(r2_kj, r2_kj); /* 5 */
        const real rg2  = std::sqrt(rg22);

        const real rgr2  = 1.0 / rg2;
        const real ra2r2 = 1.0 / ra22;
        const real rb2r2 = 1.0 / rb22;
        const real rabr2 = std::sqrt(ra2r2 * rb2r2);

        const real sin_phi2 = rg2 * rabr2 * iprod(a2, h2) * (-1);

        if (cos_phi2 < -0.5 || cos_phi2 > 0.5)
        {
            phi2 = std::asin(sin_phi2);

            if (cos_phi2 < 0)
            {
                if (phi2 > 0)
                {
                    phi2 = M_PI - phi2;
                }
                else
                {
                    phi2 = -M_PI - phi2;
                }
            }
        }
        else
        {
            phi2 = std::acos(cos_phi2);

            if (sin_phi2 < 0)
            {
                phi2 = -phi2;
            }
        }

        real xphi2 = phi2 + M_PI; /* 1 */

        /* Range mangling */
        if (xphi1 < 0)
        {
            xphi1 = xphi1 + 2 * M_PI;
        }
        else if (xphi1 >= 2 * M_PI)
        {
            xphi1 = xphi1 - 2 * M_PI;
        }

        if (xphi2 < 0)
        {
            xphi2 = xphi2 + 2 * M_PI;
        }
        else if (xphi2 >= 2 * M_PI)
        {
            xphi2 = xphi2 - 2 * M_PI;
        }

        /* Number of grid points */
        real dx = 2 * M_PI / cmap_grid->gridExtent;

        /* Where on the grid are we */
        int iphi1 = static_cast<int>(xphi1 / dx);
        int iphi2 = static_cast<int>(xphi2 / dx);

        iphi1 = cmap_setup_grid_index(iphi1, cmap_grid->gridExtent, &ip1m1, &ip1p1, &ip1p2);
        iphi2 = cmap_setup_grid_index(iphi2, cmap_grid->gridExtent, &ip2m1, &ip2p1, &ip2p2);

        const int pos1 = iphi1 * cmap_grid->gridExtent + iphi2;
        const int pos2 = ip1p1 * cmap_grid->gridExtent + iphi2;
        const int pos3 = ip1p1 * cmap_grid->gridExtent + ip2p1;
        const int pos4 = iphi1 * cmap_grid->gridExtent + ip2p1;

        ty[0] = cmapd[pos1 * 4];
        ty[1] = cmapd[pos2 * 4];
        ty[2] = cmapd[pos3 * 4];
        ty[3] = cmapd[pos4 * 4];

        ty1[0] = cmapd[pos1 * 4 + 1];
        ty1[1] = cmapd[pos2 * 4 + 1];
        ty1[2] = cmapd[pos3 * 4 + 1];
        ty1[3] = cmapd[pos4 * 4 + 1];

        ty2[0] = cmapd[pos1 * 4 + 2];
        ty2[1] = cmapd[pos2 * 4 + 2];
        ty2[2] = cmapd[pos3 * 4 + 2];
        ty2[3] = cmapd[pos4 * 4 + 2];

        ty12[0] = cmapd[pos1 * 4 + 3];
        ty12[1] = cmapd[pos2 * 4 + 3];
        ty12[2] = cmapd[pos3 * 4 + 3];
        ty12[3] = cmapd[pos4 * 4 + 3];

        /* Switch to degrees */
        dx    = 360.0 / cmap_grid->gridExtent;
        xphi1 = xphi1 * gmx::c_rad2Deg;
        xphi2 = xphi2 * gmx::c_rad2Deg;

        for (int i = 0; i < 4; i++) /* 16 */
        {
            tx[i]      = ty[i];
            tx[i + 4]  = ty1[i] * dx;
            tx[i + 8]  = ty2[i] * dx;
            tx[i + 12] = ty12[i] * dx * dx;
        }

        std::array<real, 16> tc = { 0 };
        for (int idx = 0; idx < 16; idx++) /* 1056 */
        {
            for (int k = 0; k < 16; k++)
            {
                tc[idx] += cmap_coeff_matrix[k * 16 + idx] * tx[k];
            }
        }

        const real tt = (xphi1 - iphi1 * dx) / dx;
        const real tu = (xphi2 - iphi2 * dx) / dx;

        real e   = 0;
        real df1 = 0;
        real df2 = 0;

        for (int i = 3; i >= 0; i--)
        {
            l1 = loop_index[i][3];
            l2 = loop_index[i][2];
            l3 = loop_index[i][1];

            e = tt * e + ((tc[i * 4 + 3] * tu + tc[i * 4 + 2]) * tu + tc[i * 4 + 1]) * tu + tc[i * 4];
            df1 = tu * df1 + (3.0 * tc[l1] * tt + 2.0 * tc[l2]) * tt + tc[l3];
            df2 = tt * df2 + (3.0 * tc[i * 4 + 3] * tu + 2.0 * tc[i * 4 + 2]) * tu + tc[i * 4 + 1];
        }

        const real fac = gmx::c_rad2Deg / dx;
        df1            = df1 * fac;
        df2            = df2 * fac;

        /* CMAP energy */
        vtot += e;

        /* Do forces - first torsion */
        accumulateCmapForces(
                x, f, fshift, pbc, r1_ij, r1_kj, r1_kl, a1, b1, h1, ra2r1, rb2r1, rgr1, rg1, a1i, a1j, a1k, a1l, df1, t11, t21);

        /* Do forces - second torsion */
        accumulateCmapForces(
                x, f, fshift, pbc, r2_ij, r2_kj, r2_kl, a2, b2, h2, ra2r2, rb2r2, rgr2, rg2, a2i, a2j, a2k, a2l, df2, t12, t22);
    }
    return vtot;
}

namespace
{

//! \cond
/***********************************************************
 *
 *   G R O M O S  9 6   F U N C T I O N S
 *
 ***********************************************************/
real g96harmonic(real kA, real kB, real xA, real xB, real x, real lambda, real* V, real* F)
{
    const real half = 0.5;
    real       L1, kk, x0, dx, dx2;
    real       v, f, dvdlambda;

    L1 = 1.0 - lambda;
    kk = L1 * kA + lambda * kB;
    x0 = L1 * xA + lambda * xB;

    dx  = x - x0;
    dx2 = dx * dx;

    f         = -kk * dx;
    v         = half * kk * dx2;
    dvdlambda = half * (kB - kA) * dx2 + (xA - xB) * kk * dx;

    *F = f;
    *V = v;

    return dvdlambda;

    /* That was 21 flops */
}

template<BondedKernelFlavor flavor>
real g96bonds(int             nbonds,
              const t_iatom   forceatoms[],
              const t_iparams forceparams[],
              const rvec      x[],
              rvec4           f[],
              rvec            fshift[],
              const t_pbc*    pbc,
              real            lambda,
              real*           dvdlambda,
              gmx::ArrayRef<const real> /*charge*/,
              t_fcdata gmx_unused*     fcd,
              t_disresdata gmx_unused* disresdata,
              t_oriresdata gmx_unused* oriresdata,
              int gmx_unused*          global_atom_index)
{
    int  i, ki, ai, aj, type;
    real dr2, fbond, vbond, vtot;
    rvec dx;

    vtot = 0.0;
    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];

        ki  = pbc_rvec_sub(pbc, x[ai], x[aj], dx); /*   3      */
        dr2 = iprod(dx, dx);                       /*   5		*/

        *dvdlambda += g96harmonic(forceparams[type].harmonic.krA,
                                  forceparams[type].harmonic.krB,
                                  forceparams[type].harmonic.rA,
                                  forceparams[type].harmonic.rB,
                                  dr2,
                                  lambda,
                                  &vbond,
                                  &fbond);

        vtot += 0.5 * vbond; /* 1*/

        spreadBondForces<flavor>(fbond, dx, ai, aj, f, ki, fshift); /* 15 */
    } /* 44 TOTAL	*/
    return vtot;
}

real g96bond_angle(const rvec xi, const rvec xj, const rvec xk, const t_pbc* pbc, rvec r_ij, rvec r_kj, int* t1, int* t2)
/* Return value is the angle between the bonds i-j and j-k */
{
    real costh;

    *t1 = pbc_rvec_sub(pbc, xi, xj, r_ij); /*  3		*/
    *t2 = pbc_rvec_sub(pbc, xk, xj, r_kj); /*  3		*/

    costh = cos_angle(r_ij, r_kj); /* 25		*/
    /* 41 TOTAL	*/
    return costh;
}

template<BondedKernelFlavor flavor>
real g96angles(int             nbonds,
               const t_iatom   forceatoms[],
               const t_iparams forceparams[],
               const rvec      x[],
               rvec4           f[],
               rvec            fshift[],
               const t_pbc*    pbc,
               real            lambda,
               real*           dvdlambda,
               gmx::ArrayRef<const real> /*charge*/,
               t_fcdata gmx_unused*     fcd,
               t_disresdata gmx_unused* disresdata,
               t_oriresdata gmx_unused* oriresdata,
               int gmx_unused*          global_atom_index)
{
    int  i, ai, aj, ak, type, m, t1, t2;
    rvec r_ij, r_kj;
    real cos_theta, dVdt, va, vtot;
    real rij_1, rij_2, rkj_1, rkj_2, rijrkj_1;
    rvec f_i, f_j, f_k;

    vtot = 0.0;
    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];
        ak   = forceatoms[i++];

        cos_theta = g96bond_angle(x[ai], x[aj], x[ak], pbc, r_ij, r_kj, &t1, &t2);

        *dvdlambda += g96harmonic(forceparams[type].harmonic.krA,
                                  forceparams[type].harmonic.krB,
                                  forceparams[type].harmonic.rA,
                                  forceparams[type].harmonic.rB,
                                  cos_theta,
                                  lambda,
                                  &va,
                                  &dVdt);
        vtot += va;

        rij_1    = gmx::invsqrt(iprod(r_ij, r_ij));
        rkj_1    = gmx::invsqrt(iprod(r_kj, r_kj));
        rij_2    = rij_1 * rij_1;
        rkj_2    = rkj_1 * rkj_1;
        rijrkj_1 = rij_1 * rkj_1; /* 23 */

        for (m = 0; (m < DIM); m++) /*  42	*/
        {
            f_i[m] = dVdt * (r_kj[m] * rijrkj_1 - r_ij[m] * rij_2 * cos_theta);
            f_k[m] = dVdt * (r_ij[m] * rijrkj_1 - r_kj[m] * rkj_2 * cos_theta);
            f_j[m] = -f_i[m] - f_k[m];
            f[ai][m] += f_i[m];
            f[aj][m] += f_j[m];
            f[ak][m] += f_k[m];
        }

        if constexpr (computeVirial(flavor))
        {
            rvec_inc(fshift[t1], f_i);
            rvec_inc(fshift[c_centralShiftIndex], f_j);
            rvec_inc(fshift[t2], f_k); /* 9 */
        }
        /* 163 TOTAL	*/
    }
    return vtot;
}

template<BondedKernelFlavor flavor>
real cross_bond_bond(int              nbonds,
                     const t_iatom    forceatoms[],
                     const t_iparams  forceparams[],
                     const rvec       x[],
                     rvec4            f[],
                     rvec             fshift[],
                     const t_pbc*     pbc,
                     real gmx_unused  lambda,
                     real gmx_unused* dvdlambda,
                     gmx::ArrayRef<const real> /*charge*/,
                     t_fcdata gmx_unused*     fcd,
                     t_disresdata gmx_unused* disresdata,
                     t_oriresdata gmx_unused* oriresdata,
                     int gmx_unused*          global_atom_index)
{
    /* Potential from Lawrence and Skimmer, Chem. Phys. Lett. 372 (2003)
     * pp. 842-847
     */
    int  i, ai, aj, ak, type, m, t1, t2;
    rvec r_ij, r_kj;
    real vtot, vrr, s1, s2, r1, r2, r1e, r2e, krr;
    rvec f_i, f_j, f_k;

    vtot = 0.0;
    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];
        ak   = forceatoms[i++];
        r1e  = forceparams[type].cross_bb.r1e;
        r2e  = forceparams[type].cross_bb.r2e;
        krr  = forceparams[type].cross_bb.krr;

        /* Compute distance vectors ... */
        t1 = pbc_rvec_sub(pbc, x[ai], x[aj], r_ij);
        t2 = pbc_rvec_sub(pbc, x[ak], x[aj], r_kj);

        /* ... and their lengths */
        r1 = norm(r_ij);
        r2 = norm(r_kj);

        /* Deviations from ideality */
        s1 = r1 - r1e;
        s2 = r2 - r2e;

        /* Energy (can be negative!) */
        vrr = krr * s1 * s2;
        vtot += vrr;

        /* Forces */
        svmul(-krr * s2 / r1, r_ij, f_i);
        svmul(-krr * s1 / r2, r_kj, f_k);

        for (m = 0; (m < DIM); m++) /*  12	*/
        {
            f_j[m] = -f_i[m] - f_k[m];
            f[ai][m] += f_i[m];
            f[aj][m] += f_j[m];
            f[ak][m] += f_k[m];
        }

        if constexpr (computeVirial(flavor))
        {
            rvec_inc(fshift[t1], f_i);
            rvec_inc(fshift[c_centralShiftIndex], f_j);
            rvec_inc(fshift[t2], f_k); /* 9 */
        }
        /* 163 TOTAL	*/
    }
    return vtot;
}

template<BondedKernelFlavor flavor>
real cross_bond_angle(int              nbonds,
                      const t_iatom    forceatoms[],
                      const t_iparams  forceparams[],
                      const rvec       x[],
                      rvec4            f[],
                      rvec             fshift[],
                      const t_pbc*     pbc,
                      real gmx_unused  lambda,
                      real gmx_unused* dvdlambda,
                      gmx::ArrayRef<const real> /*charge*/,
                      t_fcdata gmx_unused*     fcd,
                      t_disresdata gmx_unused* disresdata,
                      t_oriresdata gmx_unused* oriresdata,
                      int gmx_unused*          global_atom_index)
{
    /* Potential from Lawrence and Skimmer, Chem. Phys. Lett. 372 (2003)
     * pp. 842-847
     */
    int  i, ai, aj, ak, type, m, t1, t2;
    rvec r_ij, r_kj, r_ik;
    real vtot, vrt, s1, s2, s3, r1, r2, r3, r1e, r2e, r3e, krt, k1, k2, k3;
    rvec f_i, f_j, f_k;

    vtot = 0.0;
    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];
        ak   = forceatoms[i++];
        r1e  = forceparams[type].cross_ba.r1e;
        r2e  = forceparams[type].cross_ba.r2e;
        r3e  = forceparams[type].cross_ba.r3e;
        krt  = forceparams[type].cross_ba.krt;

        /* Compute distance vectors ... */
        t1 = pbc_rvec_sub(pbc, x[ai], x[aj], r_ij);
        t2 = pbc_rvec_sub(pbc, x[ak], x[aj], r_kj);
        pbc_rvec_sub(pbc, x[ai], x[ak], r_ik);

        /* ... and their lengths */
        r1 = norm(r_ij);
        r2 = norm(r_kj);
        r3 = norm(r_ik);

        /* Deviations from ideality */
        s1 = r1 - r1e;
        s2 = r2 - r2e;
        s3 = r3 - r3e;

        /* Energy (can be negative!) */
        vrt = krt * s3 * (s1 + s2);
        vtot += vrt;

        /* Forces */
        k1 = -krt * (s3 / r1);
        k2 = -krt * (s3 / r2);
        k3 = -krt * (s1 + s2) / r3;
        for (m = 0; (m < DIM); m++)
        {
            f_i[m] = k1 * r_ij[m] + k3 * r_ik[m];
            f_k[m] = k2 * r_kj[m] - k3 * r_ik[m];
            f_j[m] = -f_i[m] - f_k[m];
        }

        for (m = 0; (m < DIM); m++) /*  12	*/
        {
            f[ai][m] += f_i[m];
            f[aj][m] += f_j[m];
            f[ak][m] += f_k[m];
        }

        if constexpr (computeVirial(flavor))
        {
            rvec_inc(fshift[t1], f_i);
            rvec_inc(fshift[c_centralShiftIndex], f_j);
            rvec_inc(fshift[t2], f_k); /* 9 */
        }
        /* 163 TOTAL	*/
    }
    return vtot;
}

/*! \brief Computes the potential and force for a tabulated potential */
real bonded_tab(const char*          type,
                int                  table_nr,
                const bondedtable_t* table,
                real                 kA,
                real                 kB,
                real                 r,
                real                 lambda,
                real*                V,
                real*                F)
{
    real k, tabscale, rt, eps, eps2, Yt, Ft, Geps, Heps2, Fp, VV, FF;
    int  n0, nnn;
    real dvdlambda;

    k = (1.0 - lambda) * kA + lambda * kB;

    tabscale          = table->scale;
    const real* VFtab = table->data.data();

    rt = r * tabscale;
    n0 = static_cast<int>(rt);
    if (n0 >= table->n)
    {
        gmx_fatal(FARGS,
                  "A tabulated %s interaction table number %d is out of the table range: r %f, "
                  "between table indices %d and %d, table length %d",
                  type,
                  table_nr,
                  r,
                  n0,
                  n0 + 1,
                  table->n);
    }
    eps   = rt - n0;
    eps2  = eps * eps;
    nnn   = 4 * n0;
    Yt    = VFtab[nnn];
    Ft    = VFtab[nnn + 1];
    Geps  = VFtab[nnn + 2] * eps;
    Heps2 = VFtab[nnn + 3] * eps2;
    Fp    = Ft + Geps + Heps2;
    VV    = Yt + Fp * eps;
    FF    = Fp + Geps + 2.0 * Heps2;

    *F        = -k * FF * tabscale;
    *V        = k * VV;
    dvdlambda = (kB - kA) * VV;

    return dvdlambda;

    /* That was 22 flops */
}

template<BondedKernelFlavor flavor>
real tab_bonds(int             nbonds,
               const t_iatom   forceatoms[],
               const t_iparams forceparams[],
               const rvec      x[],
               rvec4           f[],
               rvec            fshift[],
               const t_pbc*    pbc,
               real            lambda,
               real*           dvdlambda,
               gmx::ArrayRef<const real> /*charge*/,
               t_fcdata*                fcd,
               t_disresdata gmx_unused* disresdata,
               t_oriresdata gmx_unused* oriresdata,
               int gmx_unused*          global_atom_index)
{
    int  i, ki, ai, aj, type, table;
    real dr, dr2, fbond, vbond, vtot;
    rvec dx;

    vtot = 0.0;
    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];

        ki  = pbc_rvec_sub(pbc, x[ai], x[aj], dx); /*   3      */
        dr2 = iprod(dx, dx);                       /*   5		*/
        dr  = dr2 * gmx::invsqrt(dr2);             /*  10		*/

        table = forceparams[type].tab.table;

        *dvdlambda += bonded_tab("bond",
                                 table,
                                 &fcd->bondtab[table],
                                 forceparams[type].tab.kA,
                                 forceparams[type].tab.kB,
                                 dr,
                                 lambda,
                                 &vbond,
                                 &fbond); /*  22 */

        if (dr2 == 0.0)
        {
            continue;
        }


        vtot += vbond;              /* 1*/
        fbond *= gmx::invsqrt(dr2); /*   6		*/

        spreadBondForces<flavor>(fbond, dx, ai, aj, f, ki, fshift); /* 15 */
    } /* 62 TOTAL	*/
    return vtot;
}

template<BondedKernelFlavor flavor>
real tab_angles(int             nbonds,
                const t_iatom   forceatoms[],
                const t_iparams forceparams[],
                const rvec      x[],
                rvec4           f[],
                rvec            fshift[],
                const t_pbc*    pbc,
                real            lambda,
                real*           dvdlambda,
                gmx::ArrayRef<const real> /*charge*/,
                t_fcdata*                fcd,
                t_disresdata gmx_unused* disresdata,
                t_oriresdata gmx_unused* oriresdata,
                int gmx_unused*          global_atom_index)
{
    int  i, ai, aj, ak, t1, t2, type, table;
    rvec r_ij, r_kj;
    real cos_theta, cos_theta2, theta, dVdt, va, vtot;

    vtot = 0.0;
    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];
        ak   = forceatoms[i++];

        theta = bond_angle(x[ai], x[aj], x[ak], pbc, r_ij, r_kj, &cos_theta, &t1, &t2); /*  41 */

        table = forceparams[type].tab.table;

        *dvdlambda += bonded_tab("angle",
                                 table,
                                 &fcd->angletab[table],
                                 forceparams[type].tab.kA,
                                 forceparams[type].tab.kB,
                                 theta,
                                 lambda,
                                 &va,
                                 &dVdt); /*  22  */
        vtot += va;

        cos_theta2 = gmx::square(cos_theta); /*   1		*/
        if (cos_theta2 < 1)
        {
            int  m;
            real st, sth;
            real cik, cii, ckk;
            real nrkj2, nrij2;
            rvec f_i, f_j, f_k;

            st    = dVdt * gmx::invsqrt(1 - cos_theta2); /*  12		*/
            sth   = st * cos_theta;                      /*   1		*/
            nrkj2 = iprod(r_kj, r_kj);                   /*   5		*/
            nrij2 = iprod(r_ij, r_ij);

            cik = st * gmx::invsqrt(nrkj2 * nrij2); /*  12		*/
            cii = sth / nrij2;                      /*  10		*/
            ckk = sth / nrkj2;                      /*  10		*/

            for (m = 0; (m < DIM); m++) /*  39		*/
            {
                f_i[m] = -(cik * r_kj[m] - cii * r_ij[m]);
                f_k[m] = -(cik * r_ij[m] - ckk * r_kj[m]);
                f_j[m] = -f_i[m] - f_k[m];
                f[ai][m] += f_i[m];
                f[aj][m] += f_j[m];
                f[ak][m] += f_k[m];
            }

            if constexpr (computeVirial(flavor))
            {
                rvec_inc(fshift[t1], f_i);
                rvec_inc(fshift[c_centralShiftIndex], f_j);
                rvec_inc(fshift[t2], f_k);
            }
        } /* 169 TOTAL	*/
    }
    return vtot;
}

template<BondedKernelFlavor flavor>
real tab_dihs(int             nbonds,
              const t_iatom   forceatoms[],
              const t_iparams forceparams[],
              const rvec      x[],
              rvec4           f[],
              rvec            fshift[],
              const t_pbc*    pbc,
              real            lambda,
              real*           dvdlambda,
              gmx::ArrayRef<const real> /*charge*/,
              t_fcdata*                fcd,
              t_disresdata gmx_unused* disresdata,
              t_oriresdata gmx_unused* oriresdata,
              int gmx_unused*          global_atom_index)
{
    int  i, type, ai, aj, ak, al, table;
    int  t1, t2, t3;
    rvec r_ij, r_kj, r_kl, m, n;
    real phi, ddphi, vpd, vtot;

    vtot = 0.0;
    for (i = 0; (i < nbonds);)
    {
        type = forceatoms[i++];
        ai   = forceatoms[i++];
        aj   = forceatoms[i++];
        ak   = forceatoms[i++];
        al   = forceatoms[i++];

        phi = dih_angle(x[ai], x[aj], x[ak], x[al], pbc, r_ij, r_kj, r_kl, m, n, &t1, &t2, &t3); /*  84  */

        table = forceparams[type].tab.table;

        /* Hopefully phi+M_PI never results in values < 0 */
        *dvdlambda += bonded_tab("dihedral",
                                 table,
                                 &fcd->dihtab[table],
                                 forceparams[type].tab.kA,
                                 forceparams[type].tab.kB,
                                 phi + M_PI,
                                 lambda,
                                 &vpd,
                                 &ddphi);

        vtot += vpd;
        do_dih_fup<flavor>(ai, aj, ak, al, -ddphi, r_ij, r_kj, r_kl, m, n, f, fshift, pbc, x, t1, t2, t3); /* 112	*/

    } /* 227 TOTAL  */

    return vtot;
}

struct BondedInteractions
{
    BondedFunction function;
    int            nrnbIndex;
};

/*! \brief Lookup table of bonded interaction functions
 *
 * This must have as many entries as interaction_function in ifunc.cpp */
template<BondedKernelFlavor flavor>
constexpr gmx::EnumerationArray<InteractionFunction, BondedInteractions> c_bondedInteractionFunctions = {
    BondedInteractions{ bonds<flavor>, eNR_BONDS },       // InteractionFunction::Bonds
    BondedInteractions{ g96bonds<flavor>, eNR_BONDS },    // InteractionFunction::GROMOS96Bonds
    BondedInteractions{ morse_bonds<flavor>, eNR_MORSE }, // InteractionFunction::MorsePotential
    BondedInteractions{ cubic_bonds<flavor>, eNR_CUBICBONDS }, // InteractionFunction::CubicBonds
    BondedInteractions{ bond_class2<flavor>, eNR_BONDS },       // InteractionFunction::BondClass2
    BondedInteractions{ unimplemented, -1 },                   // InteractionFunction::ConnectBonds
    BondedInteractions{ bonds<flavor>, eNR_BONDS }, // InteractionFunction::HarmonicPotential
    BondedInteractions{ FENE_bonds<flavor>, eNR_FENEBONDS }, // InteractionFunction::FENEBonds
    BondedInteractions{ tab_bonds<flavor>, eNR_TABBONDS },   // InteractionFunction::TabulatedBonds
    BondedInteractions{ tab_bonds<flavor>, eNR_TABBONDS }, // InteractionFunction::TabulatedBondsNoCoupling
    BondedInteractions{ restraint_bonds<flavor>, eNR_RESTRBONDS }, // InteractionFunction::RestraintBonds
    BondedInteractions{ angles<flavor>, eNR_ANGLES },              // InteractionFunction::Angles
    BondedInteractions{ g96angles<flavor>, eNR_ANGLES }, // InteractionFunction::GROMOS96Angles
    BondedInteractions{ restrangles<flavor>, eNR_ANGLES }, // InteractionFunction::RestrictedBendingPotential
    BondedInteractions{ linear_angles<flavor>, eNR_ANGLES }, // InteractionFunction::LinearAngles
    BondedInteractions{ cross_bond_bond<flavor>, eNR_CROSS_BOND_BOND }, // InteractionFunction::CrossBondBonds
    BondedInteractions{ cross_bond_angle<flavor>, eNR_CROSS_BOND_ANGLE }, // InteractionFunction::CrossBondAngles
    BondedInteractions{ urey_bradley<flavor>, eNR_UREY_BRADLEY }, // InteractionFunction::UreyBradleyPotential
    BondedInteractions{ quartic_angles<flavor>, eNR_QANGLES }, // InteractionFunction::QuarticAngles
    BondedInteractions{ angle_class2<flavor>, eNR_ANGLES },    // InteractionFunction::AngleClass2
    BondedInteractions{ tab_angles<flavor>, eNR_TABANGLES }, // InteractionFunction::TabulatedAngles
    BondedInteractions{ pdihs<flavor>, eNR_PROPER },         // InteractionFunction::ProperDihedrals
    BondedInteractions{ rbdihs<flavor>, eNR_RB }, // InteractionFunction::RyckaertBellemansDihedrals
    BondedInteractions{ restrdihs<flavor>, eNR_PROPER }, // InteractionFunction::RestrictedTorsionPotential
    BondedInteractions{ cbtdihs<flavor>, eNR_RB }, // InteractionFunction::CombinedBendingTorsionPotential
    BondedInteractions{ rbdihs<flavor>, eNR_FOURDIH }, // InteractionFunction::FourierDihedrals
    BondedInteractions{ dihedral_class2<flavor>, eNR_PROPER }, // InteractionFunction::DihedralClass2
    BondedInteractions{ idihs<flavor>, eNR_IMPROPER }, // InteractionFunction::ImproperDihedrals
    BondedInteractions{ improper_class2<flavor>, eNR_IMPROPER }, // InteractionFunction::ImproperClass2
    BondedInteractions{ pdihs<flavor>, eNR_IMPROPER }, // InteractionFunction::PeriodicImproperDihedrals
    BondedInteractions{ tab_dihs<flavor>, eNR_TABDIHS }, // InteractionFunction::TabulatedDihedrals
    BondedInteractions{ unimplemented, eNR_CMAP }, // InteractionFunction::DihedralEnergyCorrectionMap
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::GeneralizedBorn12PolarizationUnused
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::GeneralizedBorn13PolarizationUnused
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::GeneralizedBorn14PolarizationUnused
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::GeneralizedBornPolarizationUnused
    BondedInteractions{ unimplemented, -1 },       // InteractionFunction::NonpolarSolvationUnused
    BondedInteractions{ unimplemented, eNR_NB14 }, // InteractionFunction::LennardJones14
    BondedInteractions{ unimplemented, -1 },       // InteractionFunction::Coulomb14
    BondedInteractions{ unimplemented, eNR_NB14 }, // InteractionFunction::LennardJonesCoulomb14Q
    BondedInteractions{ unimplemented, eNR_NB14 }, // InteractionFunction::LennardJonesCoulombNonBondedPairs
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::LennardJonesShortRange
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::BuckinghamShortRange
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::LennardJonesLongRangeUnused
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::BuckinghamShortRange_LR_NOLONGERUSED
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::DispersionCorrection
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::CoulombShortRange
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::CoulombLongRangeUnused
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::ReactionFieldExclusion
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::CoulombReciprocalSpace
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::LennardJonesReciprocalSpace
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::DissipativeParticleDynamics
    BondedInteractions{ polarize<flavor>, eNR_POLARIZE }, // InteractionFunction::Polarization
    BondedInteractions{ water_pol<flavor>, eNR_WPOL },    // InteractionFunction::WaterPolarization
    BondedInteractions{ thole_pol<flavor>, eNR_THOLE },   // InteractionFunction::TholePolarization
    BondedInteractions{ anharm_polarize<flavor>, eNR_ANHARM_POL }, // InteractionFunction::AnharmonicPolarization
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::PositionRestraints
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::FlatBottomedPositionRestraints
    BondedInteractions{ ta_disres, eNR_DISRES }, // InteractionFunction::DistanceRestraints
    BondedInteractions{ unimplemented, -1 },     // InteractionFunction::DistanceRestraintViolations
    BondedInteractions{ orires, eNR_ORIRES },    // InteractionFunction::OrientationRestraints
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::OrientationRestraintDeviations
    BondedInteractions{ angres<flavor>, eNR_ANGRES },   // InteractionFunction::AngleRestraints
    BondedInteractions{ angresz<flavor>, eNR_ANGRESZ }, // InteractionFunction::AngleZAxisRestraints
    BondedInteractions{ dihres<flavor>, eNR_DIHRES },   // InteractionFunction::DihedralRestraints
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::DihedralRestraintViolations
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::Constraints
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::ConstraintsNoCoupling
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::SETTLE
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::VirtualSite1
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::VirtualSite2
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::VirtualSite2FlexibleDistance
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::VirtualSite3
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::VirtualSite3FlexibleDistance
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::VirtualSite3FlexibleAngleDistance
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::VirtualSite3Outside
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::VirtualSite4FlexibleDistance
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::VirtualSite4FlexibleDistanceNormalization
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::VirtualSiteN
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::CenterOfMassPullingEnergy
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::DensityFitting
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::QuantumMechanicalRegionEnergy
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::NeuralNetworkPotentialEnergy
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::PotentialEnergy
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::KineticEnergy
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::TotalEnergy
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::ConservedEnergy
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::Temperature
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::VirialTemperatureUnused
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::PressureDispersionCorrection
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::Pressure
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::dHdLambdaConstraint
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::dVremainingdLambda
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::dEkineticdLambda
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::dVCoulombdLambda
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::dVvanderWaalsdLambda
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::dVbondeddLambda
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::dVrestraintdLambda
    BondedInteractions{ unimplemented, -1 }, // InteractionFunction::dVtemperaturedLambda
};

/*! \brief List of instantiated BondedInteractions list */
constexpr gmx::EnumerationArray<BondedKernelFlavor, gmx::EnumerationArray<InteractionFunction, BondedInteractions>>
        c_bondedInteractionFunctionsPerFlavor = {
            c_bondedInteractionFunctions<BondedKernelFlavor::ForcesSimdWhenAvailable>,
            c_bondedInteractionFunctions<BondedKernelFlavor::ForcesNoSimd>,
            c_bondedInteractionFunctions<BondedKernelFlavor::ForcesAndVirialAndEnergy>,
            c_bondedInteractionFunctions<BondedKernelFlavor::ForcesAndEnergy>
        };

//! \endcond

} // namespace

real calculateSimpleBond(const InteractionFunction ftype,
                         const int                 numForceatoms,
                         const t_iatom             forceatoms[],
                         const t_iparams           forceparams[],
                         const rvec                x[],
                         rvec4                     f[],
                         rvec                      fshift[],
                         const struct t_pbc*       pbc,
                         const real                lambda,
                         real*                     dvdlambda,
                         gmx::ArrayRef<const real> charge,
                         t_fcdata*                 fcd,
                         t_disresdata*             disresdata,
                         t_oriresdata*             oriresdata,
                         int gmx_unused*           global_atom_index,
                         const BondedKernelFlavor  bondedKernelFlavor)
{
    const BondedInteractions& bonded =
            c_bondedInteractionFunctionsPerFlavor[bondedKernelFlavor][static_cast<int>(ftype)];

    real v = bonded.function(
            numForceatoms, forceatoms, forceparams, x, f, fshift, pbc, lambda, dvdlambda, charge, fcd, disresdata, oriresdata, global_atom_index);

    return v;
}

int nrnbIndex(int ftype)
{
    return c_bondedInteractionFunctions<BondedKernelFlavor::ForcesAndVirialAndEnergy>[ftype].nrnbIndex;
}
