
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
 @file ComputeSPMV.cpp

 HPCG routine
 */

#include "ComputeSPMV.hpp"
#include "ComputeSPMV_ref.hpp"
#include "ExchangeHalo.hpp"

#include "KokkosSetup.hpp"
#include "SparseMatrix.hpp"
#include "Vector.hpp"
/*!
  Routine to compute sparse matrix vector product y = Ax where:
  Precondition: First call exchange_externals to get off-processor values of x

  This routine calls the reference SpMV implementation by default, but
  can be replaced by a custom, optimized routine suited for
  the target system.

  @param[in]  A the known system matrix
  @param[in]  x the known vector
  @param[out] y the On exit contains the result: Ax.

  @return returns 0 upon success and non-zero otherwise

  @see ComputeSPMV_ref
*/
int ComputeSPMV_CUSTOM(const SparseMatrix & A, Vector & x, Vector & y);
int ComputeSPMV_KK(const SparseMatrix & A, Vector & x, Vector & y);


int ComputeSPMV(const SparseMatrix & A, Vector & x, Vector & y) {

  assert(x.localLength>=A.localNumberOfColumns); // Test vector lengths
  assert(y.localLength>=A.localNumberOfRows);
  return ComputeSPMV_KK(A, x, y);
}

int ComputeSPMV_CUSTOM(const SparseMatrix & A, Vector & x, Vector & y) {
  
    
 #ifndef HPCG_NO_MPI
  // Same as CPU code to exchange boundary data of x
  ExchangeHalo(A, x);
#endif

// Cast A, x, y to their Kokkos-based data
auto *kA = (KokkosSparseMatrix*)(A.optimizationData);


// Extract Kokkos::Views from kA, kx, ky
auto  nrow            = kA->localNumberOfRows;  // or A.localNumberOfRows
auto  nonzerosInRow_d = kA->nonzerosInRow_d;    // View<char*>
auto  mtxIndL_d       = kA->mtxIndL_d;          // View<local_int_t**>
auto  matrixValues_d  = kA->matrixValues_d;     // View<double**>
auto  xv              = x.values;             // View<double*>
auto  yv              = y.values;             // View<double*>

// Parallel SpMV on device
Kokkos::parallel_for("SpMV", Kokkos::RangePolicy<>(0, nrow),
  KOKKOS_LAMBDA(const local_int_t i) {
    double sum = 0.0;
    // nonzerosInRow_d(i) is a 'char' in HPCG, so cast if needed
    int nnz = (int)(nonzerosInRow_d(i));
    for (int j=0; j < nnz; j++) {
      sum += matrixValues_d(i, j) * xv(mtxIndL_d(i, j));
    }
    yv(i) = sum;
  }
);

// Optionally fence if you need to ensure completion before proceeding:
Kokkos::fence("SpMV");
  return 0;  // Success
}


int ComputeSPMV_KK(const SparseMatrix & A, Vector & x, Vector & y) {
  
    
 #ifndef HPCG_NO_MPI
  // Same as CPU code to exchange boundary data of x
  ExchangeHalo(A, x);
#endif

  //Ensure matrix is optimized for Kokkos
    if (!A.optimizationData) {
        std::cerr << "ComputeSPMV: Matrix is not optimized for Kokkos!" << std::endl;
        return ComputeSPMV_ref(A, x, y);
    }

   // Cast to KokkosSparseMatrix
    auto *kA = static_cast<KokkosSparseMatrix*>(A.optimizationData);
     // Create subviews of kx and ky
  auto kx_subview = Kokkos::subview(x.values, std::make_pair(0, kA->localNumberOfRows));
  auto ky_subview = Kokkos::subview(y.values, std::make_pair(0, kA->localNumberOfRows));

  // Perform the sparse matrix-vector multiplication using Kokkos Kernels
  KokkosSparse::spmv(
      "N",               // No transpose
      1.0,               // Alpha coefficient (scaling factor for A*x)
      kA->matrixFormat,  // KokkosSparse::CrsMatrix (compressed row storage)
      kx_subview,        // Input vector x (subview)
      0.0,               // Beta coefficient (scaling factor for y, usually 0)
      ky_subview         // Output vector y (subview)
  );
}






