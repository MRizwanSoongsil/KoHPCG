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
 @file SparseMatrix.hpp

 HPCG data structures for the sparse matrix
 */

#ifndef SPARSEMATRIX_HPP
#define SPARSEMATRIX_HPP

#include <vector>
#include <cassert>
#include "Geometry.hpp"
#include "Vector.hpp"
#include "MGData.hpp"

#if __cplusplus < 201103L
// for C++03
#include <map>
typedef std::map< global_int_t, local_int_t > GlobalToLocalMap;
#else
// for C++11 or greater
#include <unordered_map>
using GlobalToLocalMap = std::unordered_map< global_int_t, local_int_t >;
#endif

#include "KokkosSetup.hpp"
// Forward declare KokkosSparseMatrix
struct KokkosSparseMatrix;

struct SparseMatrix_STRUCT {
  char  * title; //!< name of the sparse matrix
  Geometry * geom; //!< geometry associated with this matrix
  global_int_t totalNumberOfRows; //!< total number of matrix rows across all processes
  global_int_t totalNumberOfNonzeros; //!< total number of matrix nonzeros across all processes
  local_int_t localNumberOfRows; //!< number of rows local to this process
  local_int_t localNumberOfColumns;  //!< number of columns local to this process
  local_int_t localNumberOfNonzeros;  //!< number of nonzeros local to this process
  char  * nonzerosInRow;  //!< The number of nonzeros in a row will always be 27 or fewer
  global_int_t ** mtxIndG; //!< matrix indices as global values
  local_int_t ** mtxIndL; //!< matrix indices as local values
  double ** matrixValues; //!< values of matrix entries
  double ** matrixDiagonal; //!< values of matrix diagonal entries
  GlobalToLocalMap globalToLocalMap; //!< global-to-local mapping
  std::vector< global_int_t > localToGlobalMap; //!< local-to-global mapping
  mutable bool isDotProductOptimized;
  mutable bool isSpmvOptimized;
  mutable bool isMgOptimized;
  mutable bool isWaxpbyOptimized;
  /*!
   This is for storing optimized data structres created in OptimizeProblem and
   used inside optimized ComputeSPMV().
   */
  mutable struct SparseMatrix_STRUCT * Ac; // Coarse grid matrix
  mutable MGData * mgData; // Pointer to the coarse level data for this fine matrix
  void * optimizationData;  // pointer that can be used to store implementation-specific data

#ifndef HPCG_NO_MPI
  local_int_t numberOfExternalValues; //!< number of entries that are external to this process
  int numberOfSendNeighbors; //!< number of neighboring processes that will be send local data
  local_int_t totalToBeSent; //!< total number of entries to be sent
  local_int_t * elementsToSend; //!< elements to send to neighboring processes
  int * neighbors; //!< neighboring processes
  local_int_t * receiveLength; //!< lenghts of messages received from neighboring processes
  local_int_t * sendLength; //!< lenghts of messages sent to neighboring processes
  double * sendBuffer; //!< send buffer for non-blocking sends
#endif
};
typedef struct SparseMatrix_STRUCT SparseMatrix;

/*!
  Initializes the known system matrix data structure members to 0.

  @param[in] A the known system matrix
 */
inline void InitializeSparseMatrix(SparseMatrix & A, Geometry * geom) {
  A.title = 0;
  A.geom = geom;
  A.totalNumberOfRows = 0;
  A.totalNumberOfNonzeros = 0;
  A.localNumberOfRows = 0;
  A.localNumberOfColumns = 0;
  A.localNumberOfNonzeros = 0;
  A.nonzerosInRow = 0;
  A.mtxIndG = 0;
  A.mtxIndL = 0;
  A.matrixValues = 0;
  A.matrixDiagonal = 0;

  // Optimization is ON by default. The code that switches it OFF is in the
  // functions that are meant to be optimized.
  A.isDotProductOptimized = true;
  A.isSpmvOptimized       = true;
  A.isMgOptimized      = true;
  A.isWaxpbyOptimized     = true;

#ifndef HPCG_NO_MPI
  A.numberOfExternalValues = 0;
  A.numberOfSendNeighbors = 0;
  A.totalToBeSent = 0;
  A.elementsToSend = 0;
  A.neighbors = 0;
  A.receiveLength = 0;
  A.sendLength = 0;
  A.sendBuffer = 0;
#endif
  A.mgData = 0; // Fine-to-coarse grid transfer initially not defined.
  A.Ac =0;
  return;
}

/*!
  Copy values from matrix diagonal into user-provided vector.

  @param[in] A the known system matrix.
  @param[inout] diagonal  Vector of diagonal values (must be allocated before call to this function).
 */
inline void CopyMatrixDiagonal(SparseMatrix & A, Vector & diagonal) {
    double ** curDiagA = A.matrixDiagonal;
    double * dv = diagonal.values.data();
    assert(A.localNumberOfRows==diagonal.localLength);
    for (local_int_t i=0; i<A.localNumberOfRows; ++i) dv[i] = *(curDiagA[i]);
  return;
}
/*!
  Replace specified matrix diagonal value.

  @param[inout] A The system matrix.
  @param[in] diagonal  Vector of diagonal values that will replace existing matrix diagonal values.
 */
inline void ReplaceMatrixDiagonal(SparseMatrix & A, Vector & diagonal) {
    double ** curDiagA = A.matrixDiagonal;
    double * dv = diagonal.values.data();
    assert(A.localNumberOfRows==diagonal.localLength);
    for (local_int_t i=0; i<A.localNumberOfRows; ++i) *(curDiagA[i]) = dv[i];
  return;
}
/*!
  Deallocates the members of the data structure of the known system matrix provided they are not 0.

  @param[in] A the known system matrix
 */
inline void DeleteMatrix(SparseMatrix & A) {

#ifndef HPCG_CONTIGUOUS_ARRAYS
  for (local_int_t i = 0; i< A.localNumberOfRows; ++i) {
    delete [] A.matrixValues[i];
    delete [] A.mtxIndG[i];
    delete [] A.mtxIndL[i];
  }
#else
  delete [] A.matrixValues[0];
  delete [] A.mtxIndG[0];
  delete [] A.mtxIndL[0];
#endif
  if (A.title)                  delete [] A.title;
  if (A.nonzerosInRow)             delete [] A.nonzerosInRow;
  if (A.mtxIndG) delete [] A.mtxIndG;
  if (A.mtxIndL) delete [] A.mtxIndL;
  if (A.matrixValues) delete [] A.matrixValues;
  if (A.matrixDiagonal)           delete [] A.matrixDiagonal;

#ifndef HPCG_NO_MPI
  if (A.elementsToSend)       delete [] A.elementsToSend;
  if (A.neighbors)              delete [] A.neighbors;
  if (A.receiveLength)            delete [] A.receiveLength;
  if (A.sendLength)            delete [] A.sendLength;
  if (A.sendBuffer)            delete [] A.sendBuffer;
#endif

  if (A.geom!=0) { DeleteGeometry(*A.geom); delete A.geom; A.geom = 0;}
  if (A.Ac!=0) { DeleteMatrix(*A.Ac); delete A.Ac; A.Ac = 0;} // Delete coarse matrix
  if (A.mgData!=0) { DeleteMGData(*A.mgData); delete A.mgData; A.mgData = 0;} // Delete MG data
  return;
}

#endif // SPARSEMATRIX_HPP



#ifndef KOKKOS_SPARSE_MATRIX_HPP
#define KOKKOS_SPARSE_MATRIX_HPP


#include <vector>
#include "Geometry.hpp"    
#include "Vector.hpp"      
#include "MGData.hpp"      
#include "KokkosSetup.hpp" 
#include "SparseMatrix.hpp"

// Forward-declare HPCG's global/local int
// HPCG typically has these definitions somewhere in Geometry.hpp


// We assume HPCG's max row length is small (<= 27).
// For a more generic approach, you'd store a compressed structure 
// or a 1D array with row-offsets.
static const int HPCG_MAX_ROW_ENTRIES = 27;

// A Kokkos-based representation of HPCG's SparseMatrix
struct KokkosSparseMatrix {
  // Basic metadata
  char* title;
  Geometry* geom;

  global_int_t totalNumberOfRows;
  global_int_t totalNumberOfNonzeros;
  local_int_t  localNumberOfRows;
  local_int_t  localNumberOfColumns;
  local_int_t  localNumberOfNonzeros;

  // We store row lengths in a 1D array:
  // HPCG stored them as a `char*`, but we'll use int/char in a Kokkos View:
  Kokkos::View<char*>        nonzerosInRow_d; 

  // Global column indices:
  // 2D: [localNumberOfRows, HPCG_MAX_ROW_ENTRIES]
  Kokkos::View<global_int_t**> mtxIndG_d;

  // Local column indices:
  Kokkos::View<local_int_t**>  mtxIndL_d;

  // Matrix values (same 2D shape):
  Kokkos::View<double**>    matrixValues_d;

  // Diagonal values stored separately in 1D:
  // HPCG normally has `matrixDiagonal[i]` point inside row i's data.
  // We simplify by storing the diagonal in a separate array. 
  Kokkos::View<double*>     matrixDiagonal_d;


  Kokkos::View<local_int_t*> row_map_d;     
  Kokkos::View<local_int_t*> col_indices_d; 
  Kokkos::View<double*>      values_d; 

  

  // Flags
  bool isDotProductOptimized;
  bool isSpmvOptimized;
  bool isMgOptimized;
  bool isWaxpbyOptimized;

  // For MG
  // We'll skip a full Kokkos-based MG data structure and just store pointers:
  // (in real HPCG Kokkos port you might convert everything)
  struct KokkosSparseMatrix* Ac;   // Coarse grid matrix
  MGData* mgData;
  void*   optimizationData;
   
  MatrixType matrixFormat; // KokkosSparse matrix type

#ifndef HPCG_NO_MPI
  // HPCG's MPI data (for demonstration, we store them as Kokkos views too).
  local_int_t numberOfExternalValues;
  int         numberOfSendNeighbors;
  local_int_t totalToBeSent;

  // HPCG stores these as raw pointers, we make them Kokkos Views for uniformity
  Kokkos::View<local_int_t*> elementsToSend_d;
  Kokkos::View<int*>         neighbors_d;
  Kokkos::View<local_int_t*> receiveLength_d;
  Kokkos::View<local_int_t*> sendLength_d;
  Kokkos::View<double*>      sendBuffer_d;
#endif


// KernelHandle kh;    
// bool is_symmetric = true;
};


extern int blocksize;

inline KokkosSparseMatrix* CreateKokkosSparseMatrixFromRaw(const SparseMatrix & A) {
  // 1) Allocate KokkosSparseMatrix structure
  auto * kA = new KokkosSparseMatrix();
  
  // 2) Fill metadata
  kA->title                 = A.title;
  kA->geom                  = A.geom;
  kA->totalNumberOfRows     = A.totalNumberOfRows;
  kA->totalNumberOfNonzeros = A.totalNumberOfNonzeros;
  kA->localNumberOfRows     = A.localNumberOfRows;
  kA->localNumberOfColumns  = A.localNumberOfColumns;
  kA->localNumberOfNonzeros = A.localNumberOfNonzeros;
  kA->isDotProductOptimized = A.isDotProductOptimized;
  kA->isSpmvOptimized       = A.isSpmvOptimized;
  kA->isMgOptimized         = A.isMgOptimized;
  kA->isWaxpbyOptimized     = A.isWaxpbyOptimized;
  kA->Ac                    = nullptr;
  kA->mgData                = nullptr;
  kA->optimizationData      = nullptr;

  // 3) Allocate & Copy Standard HPCG Views (Retained)
  constexpr int HPCG_MAX_ROW_ENTRIES = 27;
  local_int_t nrows = A.localNumberOfRows;
  local_int_t nnz = A.localNumberOfNonzeros;
  local_int_t ncols = A.localNumberOfColumns;

  kA->nonzerosInRow_d  = Kokkos::View<char*>("nonzerosInRow", nrows);
  kA->mtxIndG_d        = Kokkos::View<global_int_t**>("mtxIndG_d", nrows, HPCG_MAX_ROW_ENTRIES);
  kA->mtxIndL_d        = Kokkos::View<local_int_t**>("mtxIndL_d", nrows, HPCG_MAX_ROW_ENTRIES);
  kA->matrixValues_d   = Kokkos::View<double**>("matrixValues_d", nrows, HPCG_MAX_ROW_ENTRIES);
  kA->matrixDiagonal_d = Kokkos::View<double*>("matrixDiagonal_d", nrows);

    

  // 4) Allocate Views for CRS Format
  Kokkos::View<local_int_t*> row_map_d("row_map", nrows + 1);
  Kokkos::View<local_int_t*> col_indices_d("col_indices", nnz);
  Kokkos::View<double*> values_d("values", nnz);

  // 5) Create Host Mirrors
  auto h_nnz  = Kokkos::create_mirror_view(kA->nonzerosInRow_d);
  auto h_gInd = Kokkos::create_mirror_view(kA->mtxIndG_d);
  auto h_lInd = Kokkos::create_mirror_view(kA->mtxIndL_d);
  auto h_vals = Kokkos::create_mirror_view(kA->matrixValues_d);
  auto h_diag = Kokkos::create_mirror_view(kA->matrixDiagonal_d);

  auto row_map_h = Kokkos::create_mirror_view(row_map_d);
  auto col_indices_h = Kokkos::create_mirror_view(col_indices_d);
  auto values_h = Kokkos::create_mirror_view(values_d);

  // 6) Copy Data from HPCG to Host
  local_int_t row_offset = 0;
  row_map_h(0) = 0; // First entry is always 0
  for (local_int_t i = 0; i < nrows; ++i) {
    char nnz_i = A.nonzerosInRow[i];
    h_nnz(i) = nnz_i;
    row_map_h(i) = row_offset;  // Start of row i
    for (char j = 0; j < nnz_i; ++j) {
      h_gInd(i,j) = A.mtxIndG[i][j];
      h_lInd(i,j) = A.mtxIndL[i][j];
      h_vals(i,j) = A.matrixValues[i][j];

      // Fill CRS format
      col_indices_h(row_offset) = A.mtxIndL[i][j];  
      values_h(row_offset) = A.matrixValues[i][j];  
      row_offset++;
    }
    for (int j = nnz_i; j < HPCG_MAX_ROW_ENTRIES; j++) {
      h_gInd(i,j) = 0;
      h_lInd(i,j) = -1;
      h_vals(i,j) = 0.0;
    }
    h_diag(i) = *(A.matrixDiagonal[i]);
  }
  row_map_h(nrows) = row_offset; // Last entry in row_map

  // 7) Copy Data to Device
  Kokkos::deep_copy(kA->nonzerosInRow_d,  h_nnz);
  Kokkos::deep_copy(kA->mtxIndG_d,        h_gInd);
  Kokkos::deep_copy(kA->mtxIndL_d,        h_lInd);
  Kokkos::deep_copy(kA->matrixValues_d,   h_vals);
  Kokkos::deep_copy(kA->matrixDiagonal_d, h_diag);
  
  //Kokkos::deep_copy(kA->row_map_d, row_map_h);
  //Kokkos::deep_copy(kA->col_indices_d, col_indices_h);
  //Kokkos::deep_copy(kA->values_d, values_h);

  // 8) Create CRS Matrix
 
  using CrsMatrix = KokkosSparse::CrsMatrix<Scalar, Ordinal, ExecSpace, void, SizeType>;
  CrsMatrix crs_matrix("CSR_Matrix", nrows, nrows, nnz, values_d, row_map_d, col_indices_d);


  #ifdef USE_CRS
    kA->matrixFormat = crs_matrix;
    std::cout << "Using CRS Matrix Format\n";
  #elif defined(USE_BSR) // Corrected to use 'defined' for proper preprocessor check
    
    MatrixType bsr_matrix(crs_matrix, blocksize);
    kA->matrixFormat = bsr_matrix;
    std::cout << "Using BSR Matrix Format with block size:" << blocksize << "\n";
  #else
    std::cout << "Unknown Matrix Format\n";
  #endif

  // kA->kh.create_gs_handle(KokkosSparse::GS_DEFAULT);

 

  // 9) Handle MPI Data (If Enabled)
#ifndef HPCG_NO_MPI
  kA->numberOfExternalValues = A.numberOfExternalValues;
  kA->numberOfSendNeighbors  = A.numberOfSendNeighbors;
  kA->totalToBeSent          = A.totalToBeSent;

  if (A.totalToBeSent > 0 && A.elementsToSend) {
    kA->elementsToSend_d = Kokkos::View<local_int_t*>("elementsToSend_d", A.totalToBeSent);
    auto host_elts = Kokkos::create_mirror_view(kA->elementsToSend_d);
    for (local_int_t i = 0; i < A.totalToBeSent; i++) {
      host_elts(i) = A.elementsToSend[i];
    }
    Kokkos::deep_copy(kA->elementsToSend_d, host_elts);
  }

  if (A.sendBuffer && A.totalToBeSent > 0) {
    kA->sendBuffer_d = Kokkos::View<double*>("sendBuffer_d", A.totalToBeSent);
    auto host_sbuf  = Kokkos::create_mirror_view(kA->sendBuffer_d);
    for (local_int_t i = 0; i < A.totalToBeSent; i++) {
      host_sbuf(i) = A.sendBuffer[i];
    }
    Kokkos::deep_copy(kA->sendBuffer_d, host_sbuf);
  }
#endif

  // 10) Recursive Conversion of `A.Ac`
  if (A.Ac) {
    kA->Ac = CreateKokkosSparseMatrixFromRaw(*A.Ac);
  }

  return kA;
}


inline void DeleteKokkosSparseMatrix(KokkosSparseMatrix &kA) {
    // Reset Kokkos views to release memory
    kA.nonzerosInRow_d = Kokkos::View<char*>();
    kA.mtxIndG_d = Kokkos::View<global_int_t**>();
    kA.mtxIndL_d = Kokkos::View<local_int_t**>();
    kA.matrixValues_d = Kokkos::View<double**>();
    kA.matrixDiagonal_d = Kokkos::View<double*>();

    kA.row_map_d = Kokkos::View<local_int_t*>();
    kA.col_indices_d = Kokkos::View<local_int_t*>();
    kA.values_d = Kokkos::View<double*>();

#ifndef HPCG_NO_MPI
    kA.elementsToSend_d = Kokkos::View<local_int_t*>();
    kA.neighbors_d = Kokkos::View<int*>();
    kA.receiveLength_d = Kokkos::View<local_int_t*>();
    kA.sendLength_d = Kokkos::View<local_int_t*>();
    kA.sendBuffer_d = Kokkos::View<double*>();
#endif

    // Free dynamically allocated title string
    if (kA.title) {
        delete[] kA.title;
        kA.title = nullptr;
    }

    // Free dynamically allocated geometry structure
    if (kA.geom) {
        delete kA.geom;
        kA.geom = nullptr;
    }

    // Free coarse grid matrix if it exists
    if (kA.Ac) {
        DeleteKokkosSparseMatrix(*kA.Ac); // Recursively delete coarse grid matrix
        delete kA.Ac;
        kA.Ac = nullptr;
    }

    // Free MG data if it exists
    if (kA.mgData) {
        delete kA.mgData;
        kA.mgData = nullptr;
    }

    // Free optimization data if it exists
    if (kA.optimizationData) {
        delete kA.optimizationData;
        kA.optimizationData = nullptr;
    }

    // Reset metadata fields
    kA.totalNumberOfRows = 0;
    kA.totalNumberOfNonzeros = 0;
    kA.localNumberOfRows = 0;
    kA.localNumberOfColumns = 0;
    kA.localNumberOfNonzeros = 0;

#ifndef HPCG_NO_MPI
    kA.numberOfExternalValues = 0;
    kA.numberOfSendNeighbors = 0;
    kA.totalToBeSent = 0;
#endif

    kA.isDotProductOptimized = false;
    kA.isSpmvOptimized = false;
    kA.isMgOptimized = false;
    kA.isWaxpbyOptimized = false;

    // Reset matrix format
    kA.matrixFormat = MatrixType();

    // Destroy kernel handle if necessary
    // kA.kh.destroy_gs_handle();
}



#endif // SPARSEMATRIX_KOKKOS_BRIDGE_HPP
