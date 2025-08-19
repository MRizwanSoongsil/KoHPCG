
//@HEADER
// ***************************************************
//
// HPCG: High Performance Conjugate Gradient Benchmark
//
// Contact:
// Michael A. Heroux ( maherou@sandia.gov)
// Jack Dongarra     (dongarra@eecs.utk.edu)
// Piotr Luszczek    (luszczek@eecs.utk.edu)
//
// ***************************************************
//@HEADER

/*!
 @file ComputeWAXPBY.cpp

 HPCG routine
 */

#include "ComputeWAXPBY.hpp"
#include "ComputeWAXPBY_ref.hpp"
#include "ExchangeHalo.hpp"
#include "KokkosSetup.hpp"



/*!
  Routine to compute the update of a vector with the sum of two
  scaled vectors where: w = alpha*x + beta*y

  This routine calls the reference WAXPBY implementation by default, but
  can be replaced by a custom, optimized routine suited for
  the target system.

  @param[in] n the number of vector elements (on this processor)
  @param[in] alpha, beta the scalars applied to x and y respectively.
  @param[in] x, y the input vectors
  @param[out] w the output vector
  @param[out] isOptimized should be set to false if this routine uses the reference implementation (is not optimized); otherwise leave it unchanged

  @return returns 0 upon success and non-zero otherwise

  @see ComputeWAXPBY_ref
*/

int ComputeWAXPBY(const local_int_t n, const double alpha, const Vector & x,
    const double beta, const Vector & y, Vector & w, bool & isOptimized) {
    
    isOptimized = true;
    auto xView = x.values;
    auto yView = y.values;
    auto wView = w.values;

    if (alpha == 1.0) {
        // Case: W = X + beta * Y
        Kokkos::parallel_for("ComputeWAXPBY_Alpha1", Kokkos::RangePolicy<>(0, n),
        KOKKOS_LAMBDA(const int i) {
            wView(i) = xView(i) + beta * yView(i);
        });
    }
    else if (beta == 1.0) {
        // Case: W = alpha * X + Y
        Kokkos::parallel_for("ComputeWAXPBY_Beta1", Kokkos::RangePolicy<>(0, n),
        KOKKOS_LAMBDA(const int i) {
            wView(i) = alpha * xView(i) + yView(i);
        });
    }
    else {
        // General Case: W = alpha * X + beta * Y
        Kokkos::parallel_for("ComputeWAXPBY_General", Kokkos::RangePolicy<>(0, n),
        KOKKOS_LAMBDA(const int i) {
            wView(i) = alpha * xView(i) + beta * yView(i);
        });
    }

    return 0;
}



