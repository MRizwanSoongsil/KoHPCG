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
 @file ComputeSYMGS.cpp

 HPCG routine
 */

#include "ComputeSYMGS.hpp"
#include "ComputeSYMGS_ref.hpp"

/*!
  Routine to compute one step of symmetric Gauss-Seidel:

  Assumption about the structure of matrix A:
  - Each row 'i' of the matrix has nonzero diagonal value whose address is matrixDiagonal[i]
  - Entries in row 'i' are ordered such that:
       - lower triangular terms are stored before the diagonal element.
       - upper triangular terms are stored after the diagonal element.
       - No other assumptions are made about entry ordering.

  Symmetric Gauss-Seidel notes:
  - We use the input vector x as the RHS and start with an initial guess for y of all zeros.
  - We perform one forward sweep.  Since y is initially zero we can ignore the upper triangular terms of A.
  - We then perform one back sweep.
       - For simplicity we include the diagonal contribution in the for-j loop, then correct the sum after

  @param[in] A the known system matrix
  @param[in] r the input vector
  @param[inout] x On entry, x should contain relevant values, on exit x contains the result of one symmetric GS sweep with r as the RHS.

  @return returns 0 upon success and non-zero otherwise

  @warning Early versions of this kernel (Version 1.1 and earlier) had the r and x arguments in reverse order, and out of sync with other kernels.

  @see ComputeSYMGS_ref
*/



#include "ComputeSYMGS.hpp"
#include "ComputeSYMGS_ref.hpp"
#include "SparseMatrix.hpp"
#include "Vector.hpp"
#include "ExchangeHalo.hpp"
#include "KokkosSetup.hpp" // For RangePolicy, etc.



// Sample Kokkos-based SYMGS that avoids repeated allocations:
int ComputeSYMGS(const SparseMatrix &A, const Vector &r, Vector &x) {
  // 1) Check input sizes for safety (mirrors your assert)
  assert(x.localLength == A.localNumberOfColumns);
if (!A.optimizationData) {
    std::cout << "ComputeSYMGS: Matrix is not optimized for Kokkos. Falling back to reference implementation.\n";
    return ComputeSYMGS_ref(A, r, x);
  }

  auto *kA = static_cast<KokkosSparseMatrix*>(A.optimizationData);

#ifndef HPCG_NO_MPI
  ExchangeHalo(A, x);
#endif

  // Extract the necessary Kokkos views
  const local_int_t nrow = A.localNumberOfRows;
  auto diag      = kA->matrixDiagonal_d;
  auto values    = kA->matrixValues_d;
  auto indices   = kA->mtxIndL_d;
  auto nnzInRow  = kA->nonzerosInRow_d;

  auto rv = r.values;
  auto xv = x.values;

  // 2) Create a device-side temporary vector x_temp (size = nrow)
  Kokkos::View<double*> x_temp("x_temp", x.localLength);

  // 3) Initialize x_temp by copying x
  Kokkos::deep_copy(x_temp, xv);

  // --------------------------------------
  // Forward Sweep (i = 0 to nrow-1)
  // --------------------------------------
   // 1) Forward Sweep: read from x, write to x_temp
  Kokkos::parallel_for("SYMGS_forward",
    Kokkos::RangePolicy<ExecSpace>(0, nrow),
    KOKKOS_LAMBDA(const local_int_t i)
  {
    // Start with right-hand side
    double sum = rv(i);
    // Subtract off-diagonal contributions
    const int cur_nnz = nnzInRow(i);
    for(int j = 0; j < cur_nnz; j++) {
      const local_int_t col = indices(i, j);
      sum -= values(i, j) * xv(col);  // reading from the old x
    }
    // Add back diagonal contribution
    sum += xv(i) * diag(i);

    x_temp(i) = sum / diag(i);
    // x_temp(i) = old_x(i) + (new_val - old_x(i)) = new_val  (since omega=1.0)
    x_temp(i) = xv(i) + (x_temp(i) - xv(i));
  });
  Kokkos::fence("SYMGS Forward Sweep");

  // 2) Backward Sweep: read from x_temp (the forward-updated values!), write back to x_temp
  Kokkos::parallel_for("SYMGS_backward",
    Kokkos::RangePolicy<ExecSpace>(0, nrow),
    KOKKOS_LAMBDA(const local_int_t idx)
  {
    // Reverse index for backward pass
    const local_int_t i = nrow - 1 - idx;

    double sum = rv(i);
    const int cur_nnz = nnzInRow(i);
    // Now we read from x_temp, not from x
    for(int j = 0; j < cur_nnz; j++) {
      const local_int_t col = indices(i, j);
      sum -= values(i, j) * x_temp(col);  // reading forward-updated values
    }
    sum += x_temp(i) * diag(i);

    xv(i) = sum / diag(i);
    // x_temp(i) = old_x_temp(i) + (new_val - old_x_temp(i)) = new_val
    xv(i) = x_temp(i) + (xv(i) - x_temp(i));
  });
  Kokkos::fence("SYMGS Backward Sweep");

  // Done
  return 0;
}





/**
 * Performs a Symmetric Gauss-Seidel (SGS) sweep on the given sparse matrix A.
 * This implementation assumes that the matrix A has been optimized using Kokkos structures.
 * 
 * @param A       The sparse matrix in Kokkos format.
 * @param b       The right-hand side vector.
 * @param x       The solution vector (initial guess should be provided).
*/

int ComputeSYMGS_Actual(const SparseMatrix &A, const Vector &r, Vector &x) {


   // Ensure the vector length matches the number of columns in the matrix
    assert(x.localLength == A.localNumberOfColumns);

    // Get the number of rows in the matrix
    const local_int_t nrow = A.localNumberOfRows;
    
    // Access the diagonal elements of the matrix
    double **matrixDiagonal = A.matrixDiagonal;

    // Alias for input vector values and solution vector values
    const double *const rv = r.values.data();
    double *const xv = x.values.data();
    

    // Temporary vector to store intermediate results
    Vector x_temp;
    InitializeVector(x_temp, x.localLength);
    CopyVector(x, x_temp);

       // Forward sweep: Update the solution vector values sequentially from top to bottom
        #pragma omp parallel for
        for(local_int_t i = 0; i < nrow; i++) {
            double sum = rv[i]; // Start with the right-hand side value
            const double* const cur_vals = A.matrixValues[i]; // Nonzero values in row i
            const local_int_t* const cur_inds = A.mtxIndL[i]; // Column indices of nonzeros in row i
            const int cur_nnz = A.nonzerosInRow[i]; // Number of nonzeros in row i
            const double currentDiagonal = matrixDiagonal[i][0]; // Diagonal element of row i
         //   printf("currentDiagonal: %f\n", currentDiagonal);

            // Subtract the contributions from other variables
            for(int j = 0; j < cur_nnz; j++) {
                sum -= cur_vals[j] * xv[cur_inds[j]];
            }
            sum += xv[i] * currentDiagonal; // Add back the diagonal contribution
            x_temp.values[i] = sum / currentDiagonal;

          
           x_temp.values[i] = xv[i] + (x_temp.values[i] - xv[i]);

          }

        // Copy the updated values from the temporary vector back to the solution vector
        // #pragma omp parallel for
        // for(local_int_t i = 0; i < nrow; i++) {
        //     xv[i] = x_temp.values[i];
        // }

        // Backward sweep: Update the solution vector values sequentially from bottom to top
        #pragma omp parallel for
        for(local_int_t i = nrow - 1; i >= 0; i--) {
            double sum = rv[i]; // Start with the right-hand side value
            const double* const cur_vals = A.matrixValues[i]; // Nonzero values in row i
            const local_int_t* const cur_inds = A.mtxIndL[i]; // Column indices of nonzeros in row i
            const int cur_nnz = A.nonzerosInRow[i]; // Number of nonzeros in row i
            const double currentDiagonal = matrixDiagonal[i][0]; // Diagonal element of row i
          //  printf("currentDiagonal: %f\n", currentDiagonal);

            // Subtract the contributions from other variables
            for(int j = 0; j < cur_nnz; j++) {
                sum -= cur_vals[j] * x_temp.values[cur_inds[j]];
            }
            sum += x_temp.values[i] * currentDiagonal; // Add back the diagonal contribution
            xv[i] = sum / currentDiagonal;

           
           xv[i] = x_temp.values[i] +  (xv[i] - x_temp.values[i]);
        }

        // Copy the updated values from the temporary vector back to the solution vector
        // #pragma omp parallel for
        // for(local_int_t i = 0; i < nrow; i++) {        
        //     xv[i] = x_temp.values[i];
        // }

    // Deallocate the temporary vector
    DeleteVector(x_temp);
    
    // Ensure the function ends correctly
    return 0; // success
}







