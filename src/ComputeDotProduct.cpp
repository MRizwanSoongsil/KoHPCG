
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
 @file ComputeDotProduct.cpp

 HPCG routine
 */

#ifndef HPCG_NO_MPI
#include <mpi.h>
#include "mytimer.hpp"
#endif


#include "ComputeDotProduct.hpp"
#include "ComputeDotProduct_ref.hpp"
#include "KokkosSetup.hpp"



/*!
  Routine to compute the dot product of two vectors.

  This routine calls the reference dot-product implementation by default, but
  can be replaced by a custom routine that is optimized and better suited for
  the target system.

  @param[in]  n the number of vector elements (on this processor)
  @param[in]  x, y the input vectors
  @param[out] result a pointer to scalar value, on exit will contain the result.
  @param[out] time_allreduce the time it took to perform the communication between processes
  @param[out] isOptimized should be set to false if this routine uses the reference implementation (is not optimized); otherwise leave it unchanged

  @return returns 0 upon success and non-zero otherwise

  @see ComputeDotProduct_ref
*/

int ComputeDotProduct_CUSTOM(const local_int_t n, const Vector & x, const Vector & y,
    double & result, double & time_allreduce);

    int ComputeDotProduct_KK(const local_int_t n, const Vector & x, const Vector & y,
    double & result, double & time_allreduce);

int ComputeDotProduct(const local_int_t n, const Vector & x, const Vector & y,
    double & result, double & time_allreduce, bool & isOptimized) {
 
   isOptimized = true;
  return ComputeDotProduct_KK(n, x, y, result, time_allreduce);
}

int ComputeDotProduct_CUSTOM(const local_int_t n, const Vector & x, const Vector & y,
    double & result, double & time_allreduce) {
  assert(x.localLength >= n);
  assert(y.localLength >= n);

  double local_result = 0.0;

  if (x.values.data() == y.values.data()) {
    Kokkos::parallel_reduce(
        "dot_self", n, KOKKOS_LAMBDA(const local_int_t i, double &update) {
          update += x.values(i) * x.values(i);
        },
        local_result);
  } else {
    Kokkos::parallel_reduce(
        "dot_product", n, KOKKOS_LAMBDA(const local_int_t i, double &update) {
          update += x.values(i) * y.values(i);
        },
        local_result);
  }

#ifndef HPCG_NO_MPI
  double t0 = mytimer();
  double global_result = 0.0;
  MPI_Allreduce(&local_result, &global_result, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  result = global_result;
  time_allreduce += mytimer() - t0;
#else
  time_allreduce += 0.0;
  result = local_result;
#endif

  return 0;
}

int ComputeDotProduct_KK(const local_int_t n, const Vector & x, const Vector & y,
    double & result, double & time_allreduce) {
      assert(x.localLength >= n);
      assert(y.localLength >= n);

    // Create a scalar device view for the result
    Kokkos::View<double, MemorySpace> result_view("result_view");

    // Compute dot product using KokkosBlas
    auto x_subview = Kokkos::subview(x.values, std::make_pair(0, n));
    auto y_subview = Kokkos::subview(y.values, std::make_pair(0, n));


  if (x.values.data() == y.values.data()) {
    KokkosBlas::dot(result_view, x_subview, x_subview);
  } else {
    KokkosBlas::dot(result_view, x_subview, y_subview);
  }

    // Copy result back to host
    auto result_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), result_view);
    result = result_host();

#ifndef HPCG_NO_MPI
    // Perform MPI reduction (same as original code)
    double t0 = mytimer();
    double global_result = 0.0;
    MPI_Allreduce(&result, &global_result, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    result = global_result;
    time_allreduce += mytimer() - t0;
#else
    time_allreduce += 0.0;
    result = local_result;
#endif

//std::cout << "Kokkos::Dot Product Result: " << result <<    "     Global results: " << global_result << std::endl;

return 0;  // Success


}
