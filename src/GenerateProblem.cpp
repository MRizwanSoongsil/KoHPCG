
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
 @file GenerateProblem.cpp

 HPCG routine
 */

#ifndef HPCG_NO_MPI
#include <mpi.h>
#endif

#ifndef HPCG_NO_OPENMP
#include <omp.h>
#endif

#include "GenerateProblem.hpp"
#include "GenerateProblem_ref.hpp"

#include <Kokkos_Core.hpp>
#include "SparseMatrix.hpp"
#include "Vector.hpp"
#include "Geometry.hpp"
/*!
  Routine to generate a sparse matrix, right hand side, initial guess, and exact solution.

  @param[in]  A        The generated system matrix
  @param[inout] b      The newly allocated and generated right hand side vector (if b!=0 on entry)
  @param[inout] x      The newly allocated solution vector with entries set to 0.0 (if x!=0 on entry)
  @param[inout] xexact The newly allocated solution vector with entries set to the exact solution (if the xexact!=0 non-zero on entry)

  @see GenerateGeometry
*/
void GenerateProblem(SparseMatrix & A, Vector * b, Vector * x, Vector * xexact) {

  
  // 1) Make local copies of geometry info
  global_int_t nx   = A.geom->nx;
  global_int_t ny   = A.geom->ny;
  global_int_t nz   = A.geom->nz;
  global_int_t gnx  = A.geom->gnx;
  global_int_t gny  = A.geom->gny;
  global_int_t gnz  = A.geom->gnz;
  global_int_t gix0 = A.geom->gix0;
  global_int_t giy0 = A.geom->giy0;
  global_int_t giz0 = A.geom->giz0;

  local_int_t localNumberOfRows = nx * ny * nz; 
  assert(localNumberOfRows > 0);

  // HPCG’s total number of rows
  global_int_t totalNumberOfRows = gnx * gny * gnz;
  assert(totalNumberOfRows > 0);

  // b, x, xexact might be null; only allocate if needed
  if (b != nullptr) InitializeVector(*b, localNumberOfRows);
  if (x != nullptr) InitializeVector(*x, localNumberOfRows);
  if (xexact != nullptr) InitializeVector(*xexact, localNumberOfRows);

  double *bv=0, *xv=0, *xexactv=0;
  if (b != nullptr) bv = b->values.data();
  if (x != nullptr) xv = x->values.data();
  if (xexact != nullptr) xexactv = xexact->values.data();

  // HPCG maps
  A.localToGlobalMap.resize(localNumberOfRows);
  // We'll fill A.globalToLocalMap in a Kokkos parallel loop, but that map is a C++ container
  // that is not thread-safe. We'll do that on the host after we gather the necessary data.

  // 2) Allocate Kokkos Views for matrix data 
  //    We'll assume each row can have up to 27 entries (the 3D 27-pt stencil).
  static const int MAX_ENTRIES_PER_ROW = 27;

  Kokkos::View<char*>           nonzerosInRow_d("nonzerosInRow", localNumberOfRows);
  Kokkos::View<global_int_t**>  mtxIndG_d("mtxIndG_d", localNumberOfRows, MAX_ENTRIES_PER_ROW);
  Kokkos::View<local_int_t**>   mtxIndL_d("mtxIndL_d", localNumberOfRows, MAX_ENTRIES_PER_ROW);
  Kokkos::View<double**>        matrixValues_d("matrixValues_d", localNumberOfRows, MAX_ENTRIES_PER_ROW);

  // We also need to store a pointer to the diagonal for each row.
  // In HPCG, A.matrixDiagonal[i] is a pointer into matrixValues[i]. 
  // We’ll store the diagonal *value* separately in a 1D array (diagonalVal_d).
  // The exact location (column) is found by the code that tests `curcol == currentGlobalRow`.
  Kokkos::View<double*> diagonalVal_d("diagonalVal_d", localNumberOfRows);

  // We'll also store global row for each local row (to fill globalToLocalMap).
  Kokkos::View<global_int_t*> globalRowId_d("globalRowId_d", localNumberOfRows);

  // 3) Fill the matrix & vectors in parallel. We'll do a single parallel_for 
  //    over i in [0, localNumberOfRows). Then we compute (ix, iy, iz) from i.
  //    We'll also store numberOfNonzerosInRow(i).
  
  // We first need a way to accumulate totalNumberOfNonzeros at the end.
  // We'll do a parallel_reduce to sum them. So we wrap the filling logic in a functor:
  struct FillFunctor {
    // Inputs
    local_int_t nx_, ny_, nz_;
    global_int_t gnx_, gny_, gnz_;
    global_int_t gix0_, giy0_, giz0_;
    // Outputs
    Kokkos::View<char*>           nonzerosInRow_d;
    Kokkos::View<global_int_t**>  mtxIndG_d;
    Kokkos::View<local_int_t**>   mtxIndL_d;
    Kokkos::View<double**>        matrixValues_d;
    Kokkos::View<double*>         diagonalVal_d;
    Kokkos::View<global_int_t*>   globalRowId_d;

    KOKKOS_INLINE_FUNCTION
    FillFunctor(local_int_t nx,
                local_int_t ny,
                local_int_t nz,
                global_int_t gnx,
                global_int_t gny,
                global_int_t gnz,
                global_int_t gix0,
                global_int_t giy0,
                global_int_t giz0,
                Kokkos::View<char*>           nnzInRow,
                Kokkos::View<global_int_t**>  mtxG,
                Kokkos::View<local_int_t**>   mtxL,
                Kokkos::View<double**>        vals,
                Kokkos::View<double*>         diag,
                Kokkos::View<global_int_t*>   globRow)
    : nx_(nx), ny_(ny), nz_(nz),
      gnx_(gnx), gny_(gny), gnz_(gnz),
      gix0_(gix0), giy0_(giy0), giz0_(giz0),
      nonzerosInRow_d(nnzInRow),
      mtxIndG_d(mtxG),
      mtxIndL_d(mtxL),
      matrixValues_d(vals),
      diagonalVal_d(diag),
      globalRowId_d(globRow)
    {}

    KOKKOS_INLINE_FUNCTION
    void operator()(const local_int_t i, long long& lnnz) const {
      // Compute (ix, iy, iz) from i
      local_int_t planeSize = nx_ * ny_;
      local_int_t iz = i / planeSize; 
      local_int_t rem = i % planeSize;
      local_int_t iy = rem / nx_;
      local_int_t ix = rem % nx_;

      // Global row index
      global_int_t gix = gix0_ + ix;
      global_int_t giy = giy0_ + iy;
      global_int_t giz = giz0_ + iz;
      global_int_t currentGlobalRow = giz * (gnx_*gny_) + giy * gnx_ + gix;

      // Save global row for building globalToLocalMap
      globalRowId_d(i) = currentGlobalRow;

      // Fill the 27-pt stencil neighbors
      char numNonzeros = 0;
      double diagVal    = 0.0; // Will store the diagonal value here

      for (int sz = -1; sz <= 1; sz++) {
        global_int_t gz = giz + sz;
        if (gz < 0 || gz >= gnz_) continue; 

        for (int sy = -1; sy <= 1; sy++) {
          global_int_t gy = giy + sy;
          if (gy < 0 || gy >= gny_) continue;

          for (int sx = -1; sx <= 1; sx++) {
            global_int_t gx = gix + sx;
            if (gx < 0 || gx >= gnx_) continue;

            // Next column's global index
            global_int_t curcol = currentGlobalRow + (sz*(gnx_*gny_)) + (sy*gnx_) + sx;

            // Write matrix value:
            // Diagonal => 26.0, Off-diagonal => -1.0
            double val = (curcol == currentGlobalRow) ? 26.0 : -1.0;

            // Store in 2D row i, column numNonzeros
            mtxIndG_d(i, numNonzeros)   = curcol;       // global column
            matrixValues_d(i, numNonzeros) = val;

            if (curcol == currentGlobalRow) {
              diagVal = val; // i.e., 26.0
            }

            // local column index is unknown if we have not built globalToLocalMap for every row. 
            // HPCG normally sets mtxIndL after building the full map. We can store -1 or 0 for now:
            mtxIndL_d(i, numNonzeros) = -1;  

            numNonzeros++;
          } // end for sx
        } // end for sy
      } // end for sz

      // Save the diagonal value
      diagonalVal_d(i) = diagVal;
      nonzerosInRow_d(i) = numNonzeros;

      // Accumulate sum in the reduction
      lnnz += numNonzeros;
    }
  };

  // 4) Run the Kokkos parallel_reduce to fill all rows & compute localNumberOfNonzeros
  long long localNumberOfNonzerosLL = 0;
  FillFunctor functor(nx, ny, nz,
                      gnx, gny, gnz,
                      gix0, giy0, giz0,
                      nonzerosInRow_d,
                      mtxIndG_d,
                      mtxIndL_d,
                      matrixValues_d,
                      diagonalVal_d,
                      globalRowId_d);

  Kokkos::parallel_reduce("FillMatrix", localNumberOfRows, functor, localNumberOfNonzerosLL);
  // Now we have the total number of nonzeros in this MPI rank
  local_int_t localNumberOfNonzeros = static_cast<local_int_t>(localNumberOfNonzerosLL);

  // 5) Optionally fill b, x, xexact (on host) to match HPCG logic:
  //    "b[i] = 26.0 - ((double)(nonzerosInRow[i]-1))"
  //    "x[i] = 0.0"
  //    "xexact[i] = 1.0"
  if (b || x || xexact) {
    // Create a host mirror for nonzerosInRow_d
    auto host_nnz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), nonzerosInRow_d);

    for (local_int_t i = 0; i < localNumberOfRows; i++) {
      char n = host_nnz(i);
      if (b)      bv[i] = 26.0 - (double)(n - 1);
      if (x)      xv[i] = 0.0;
      if (xexact) xexactv[i] = 1.0;
    }
  }

  // 6) Perform the MPI all-reduce on localNumberOfNonzeros to get totalNumberOfNonzeros
  //    HPCG code typically does:
#ifndef HPCG_NO_MPI
  long long globalNnzLL = 0;
#ifdef HPCG_NO_LONG_LONG
  // HPCG might do an int-based call:
  MPI_Allreduce(&localNumberOfNonzeros, &globalNnzLL, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#else
  {
    long long lnnz = localNumberOfNonzerosLL, gnnz=0;
    MPI_Allreduce(&lnnz, &gnnz, 1, MPI_LONG_LONG_INT, MPI_SUM, MPI_COMM_WORLD);
    globalNnzLL = gnnz;
  }
#endif
  global_int_t totalNumberOfNonzeros = static_cast<global_int_t>(globalNnzLL);
#else
  global_int_t totalNumberOfNonzeros = localNumberOfNonzeros;
#endif

  assert(totalNumberOfNonzeros > 0);

  // 7) Build HPCG’s globalToLocalMap on the host
  //    We have globalRowId_d(i). We can fill A.globalToLocalMap[globalId] = i.
  //    HPCG’s map is a std::map or std::unordered_map (not threadsafe).
  {
    // Create host mirror for globalRowId_d
    auto host_globalRow = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), globalRowId_d);
    for (local_int_t i = 0; i < localNumberOfRows; i++) {
#ifndef HPCG_NO_OPENMP
      #pragma omp critical
#endif
      {
        A.globalToLocalMap[host_globalRow(i)] = i;
      }
      A.localToGlobalMap[i] = host_globalRow(i);
    }
  }

  // 8) Now we must copy from these Kokkos 2D views into HPCG’s raw arrays
  //    HPCG expects: A.mtxIndG[i], A.mtxIndL[i], A.matrixValues[i], A.matrixDiagonal[i].
  //    We do a host mirror copy, then allocate HPCG arrays row by row.

  // Allocate HPCG arrays
  char *nonzerosInRow = new char[localNumberOfRows];
  global_int_t **mtxIndG = new global_int_t*[localNumberOfRows];
  local_int_t  **mtxIndL = new local_int_t*[localNumberOfRows];
  double **matrixValues  = new double*[localNumberOfRows];
  double **matrixDiagonal= new double*[localNumberOfRows];

  // Copy back to host
  auto host_nnz     = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), nonzerosInRow_d);
  auto host_mtxIndG = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mtxIndG_d);
  auto host_mtxIndL = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mtxIndL_d);
  auto host_vals    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), matrixValues_d);
  auto host_diag    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), diagonalVal_d);

  // HPCG sometimes supports contiguous vs. non-contiguous arrays (#ifdef HPCG_CONTIGUOUS_ARRAYS).
  // We'll do the non-contiguous approach row-by-row for clarity:
  for (local_int_t i = 0; i < localNumberOfRows; i++) {
    char nnz_i = host_nnz(i);
    nonzerosInRow[i] = nnz_i;

    // Allocate row storage
    mtxIndG[i] = new global_int_t[nnz_i];
    mtxIndL[i] = new local_int_t[nnz_i];
    matrixValues[i] = new double[nnz_i];
    matrixDiagonal[i] = nullptr; // We'll assign below

    // Copy the row data
    for (int j = 0; j < nnz_i; j++) {
      mtxIndG[i][j]      = host_mtxIndG(i,j);
      matrixValues[i][j] = host_vals(i,j);
      // HPCG normally sets local column indices after building the global->local map, so let's do that:
      global_int_t gc = host_mtxIndG(i,j);
      // If we have a local index, it's A.globalToLocalMap[gc] if it exists (or -1 if remote).
      auto it = A.globalToLocalMap.find(gc);
      if (it == A.globalToLocalMap.end()) {
        // Not found => external
        mtxIndL[i][j] = -1;
      } else {
        mtxIndL[i][j] = it->second;
      }
    }

    // HPCG expects A.matrixDiagonal[i] to point to the diagonal entry 
    // inside matrixValues[i]. We find the diagonal’s global index again 
    // or simply check which j had `gc == currentGlobalRow`. 
    // But since we stored the diagonal value in host_diag(i), let's locate it:
    bool foundDiag = false;
    for (int j = 0; j < nnz_i; j++) {
      if (mtxIndG[i][j] == A.localToGlobalMap[i]) {
        // Found diagonal 
        matrixDiagonal[i] = &matrixValues[i][j];
        *(matrixDiagonal[i]) = host_diag(i); // store the known diagonal value
        foundDiag = true;
        break;
      }
    }
    if (!foundDiag) {
      // HPCG logic places 26.0 on the diagonal, but if something is off, 
      // we might have missed the row's own global index
      // This shouldn't happen if the above loops match HPCG's logic
      matrixDiagonal[i] = new double(26.0);
    }
  }

  // 9) Fill out the SparseMatrix struct
  A.title                  = nullptr;  // or set to something if you want
  A.totalNumberOfRows      = totalNumberOfRows;
  A.totalNumberOfNonzeros  = totalNumberOfNonzeros;
  A.localNumberOfRows      = localNumberOfRows;
  A.localNumberOfColumns   = localNumberOfRows; // HPCG uses square
  A.localNumberOfNonzeros  = localNumberOfNonzeros;
  A.nonzerosInRow          = nonzerosInRow;
  A.mtxIndG                = mtxIndG;
  A.mtxIndL                = mtxIndL;
  A.matrixValues           = matrixValues;
  A.matrixDiagonal         = matrixDiagonal;

  // HPCG’s built-in flags
  A.isDotProductOptimized = true;
  A.isSpmvOptimized       = true;
  A.isMgOptimized         = true;
  A.isWaxpbyOptimized     = true;

#ifndef HPCG_NO_MPI
  // HPCG’s GenerateProblem_ref doesn’t set up A’s MPI data (neighbors, etc.)
  // Typically that’s done in SetupHalo or ExchangeHalo. We'll leave them as 0.
  A.numberOfExternalValues = 0;
  A.numberOfSendNeighbors  = 0;
  A.totalToBeSent          = 0;
  A.elementsToSend = nullptr;
  A.neighbors      = nullptr;
  A.receiveLength  = nullptr;
  A.sendLength     = nullptr;
  A.sendBuffer     = nullptr;
#endif

  // HPCG sets up MG hierarchy later
  A.Ac     = nullptr;
  A.mgData = nullptr;
  A.optimizationData = nullptr;

#ifdef HPCG_DETAILED_DEBUG
  if (A.geom->rank == 0) {
    HPCG_fout << "Total global rows    = " << totalNumberOfRows << std::endl
              << "Total global nonzeros= " << totalNumberOfNonzeros << std::endl;
  }
#endif

  return; // Done
}
