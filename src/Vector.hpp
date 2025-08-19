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
 @file Vector.hpp

 HPCG data structures for dense vectors
 */

#ifndef VECTOR_HPP
#define VECTOR_HPP
#include <cassert>
#include <cstdlib>
#include "Geometry.hpp"
#include "KokkosSetup.hpp"
#include <cassert>
#include <cstdlib>

/*!
  Data structure to store a vector.

  The vector is stored in a Kokkos::View<double*> named 'values'.
 */

struct Vector_STRUCT {
  local_int_t localLength;  //!< length of local portion of the vector
  Kokkos::View<double*> values;          //!< array of values
  /*!
   This is for storing optimized data structures created in OptimizeProblem and
   used inside optimized ComputeSPMV().
   */
  void * optimizationData;

};
typedef struct Vector_STRUCT Vector;


/*!
  Initializes input vector.

  @param[in] v
  @param[in] localLength Length of local portion of input vector
 */
inline void InitializeVector(Vector & v, local_int_t localLength) {
  v.localLength = localLength;
  v.values = Kokkos::View<double*>("values", localLength);

  v.optimizationData = nullptr;
  
  return;
}

/*!
  Fill the input vector with zero values.

  @param[inout] v - On entrance v is initialized, on exit all its values are zero.
 */
inline void ZeroVector(Vector & v) {
  local_int_t localLength = v.localLength;
  Kokkos::deep_copy(v.values, 0.0);
  // double * vv = v.values;
  // for (int i=0; i<localLength; ++i) vv[i] = 0.0;
 
  return;
}
/*!
  Multiply (scale) a specific vector entry by a given value.

  @param[inout] v Vector to be modified
  @param[in] index Local index of entry to scale
  @param[in] value Value to scale by
 */
inline void ScaleVectorValue(Vector & v, local_int_t index, double value) {
  assert(index>=0 && index < v.localLength);

  double * vv = v.values.data();
  vv[index] *= value;
  
  return;
}
/*!
  Fill the input vector with pseudo-random values.

  @param[in] v
 */
inline void FillRandomVector(Vector & v) {
  local_int_t localLength = v.localLength;
  auto vv = v.values; // Get the Kokkos view

  // Use Kokkos parallel execution to initialize the values
  Kokkos::parallel_for("InitializeValues", Kokkos::RangePolicy<>(0, localLength), KOKKOS_LAMBDA(const int i) {
      vv(i) = rand() / (double)(RAND_MAX) + 1.0; // Initialize with random values
  });
  
  return;
}
/*!
  Copy input vector to output vector.

  @param[in] v Input vector
  @param[in] w Output vector
 */
inline void CopyVector(const Vector & v, Vector & w) {
  local_int_t localLength = v.localLength;
  assert(w.localLength >= localLength);
  auto vv = v.values; // Get the Kokkos view for vector v
  auto wv = w.values; // Get the Kokkos view for vector w

  // Use Kokkos parallel execution to copy values from vv to wv
  Kokkos::parallel_for("CopyValues", Kokkos::RangePolicy<>(0, localLength), KOKKOS_LAMBDA(const int i) {
      wv(i) = vv(i); // Copy each element
  });

  // Copy optimization data if it exists
  if (v.optimizationData) {
      w.optimizationData = v.optimizationData; // Copy optimization data
  }
  return;
}


/*!
  Deallocates the members of the data structure of the known system matrix provided they are not 0.

  @param[in] A the known system matrix
 */
inline void DeleteVector(Vector & v) {
  // Assuming v is a KokkosVector with a Kokkos::View<double*> named 'values'
  // No need to delete the raw pointer, Kokkos manages memory automatically
  v.values = Kokkos::View<double*>(); // Reset the view to an empty view
  v.localLength = 0;
  v.optimizationData = 0; // Reset optimizationData
  return;
}

#endif // VECTOR_HPP





