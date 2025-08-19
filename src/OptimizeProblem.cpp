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
 @file OptimizeProblem.cpp

 HPCG routine
 */

#include "OptimizeProblem.hpp"
#include "SparseMatrix.hpp"
#include "Vector.hpp"
#include "CGData.hpp"
#include <iostream>


void OptimizeMatrixRecursive(SparseMatrix & A) {
  // Delete old data if present
  if (A.optimizationData) {
    auto * oldPtr = (KokkosSparseMatrix*)(A.optimizationData);
    // Recursively delete if it has a kA->Ac?
    // or just do 'delete oldPtr;'
    delete oldPtr;
    A.optimizationData = nullptr;
  }

  // Create a new KokkosSparseMatrix from HPCG's raw arrays
  KokkosSparseMatrix * kA = CreateKokkosSparseMatrixFromRaw(A);
  // Store in A.optimizationData
  A.optimizationData = kA;

  SparseMatrix* current = A.Ac;
  while (current) {
    // Optimize the current matrix
    OptimizeMatrixRecursive(*current);
    // Move to the next matrix in the hierarchy
    current = current->Ac;
  }
}



/*!
  Optimizes the data structures used for CG iteration to increase the
  performance of the benchmark version of the preconditioned CG algorithm.

  @param[inout] A      The known system matrix, also contains the MG hierarchy in attributes Ac and mgData.
  @param[inout] data   The data structure with all necessary CG vectors preallocated
  @param[inout] b      The known right hand side vector
  @param[inout] x      The solution vector to be computed in future CG iteration
  @param[inout] xexact The exact solution vector

  @return returns 0 upon success and non-zero otherwise

  @see GenerateGeometry
  @see GenerateProblem
*/

int OptimizeProblem(SparseMatrix & A, CGData & data, Vector & b, Vector & x, Vector & xexact) {
  
 // std::cout << "Default Execution Space: " << typeid(Kokkos::DefaultExecutionSpace).name() << std::endl;
 // std::cout << "Default Memory Space: " << typeid(Kokkos::DefaultExecutionSpace::memory_space).name() << std::endl;

  
  // 1) Recursively build a device copy of the matrix
  OptimizeMatrixRecursive(A);
 
  
  std::cout << "OptimizeProblem: Done optimizing problem data.\n";

  return 0; // HPCG's default

}



// Helper function (see OptimizeProblem.hpp for details)
double OptimizeProblemMemoryUse(const SparseMatrix & A) {

  return 0.0;

}
