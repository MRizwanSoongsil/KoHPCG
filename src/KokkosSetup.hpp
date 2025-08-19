#ifndef KOKKOS_SETUP
#define KOKKOS_SETUP


#include <Kokkos_Core.hpp>
#include <KokkosBlas.hpp>
#include <KokkosSparse_CrsMatrix.hpp>
#include <KokkosSparse_spmv.hpp>
#include <KokkosSparse_BsrMatrix.hpp>
#include <KokkosSparse_gauss_seidel_handle.hpp>
#include <KokkosSparse_gauss_seidel.hpp>
#include <KokkosBlas1_dot.hpp>
#include <Kokkos_Timer.hpp>
#include <iostream>
#include "Geometry.hpp"



#define USE_BSR 

    using namespace KokkosSparse::Experimental;
    using ExecSpace = Kokkos::DefaultExecutionSpace;
    using MemorySpace = ExecSpace::memory_space;
    using Layout = Kokkos::LayoutLeft;
    using Scalar = double;
    using Ordinal = int;
    using SizeType = int;

    typedef long long global_int_t; 
    typedef int       local_int_t;

  #ifdef USE_CRS
    using MatrixType = KokkosSparse::CrsMatrix<Scalar, Ordinal, ExecSpace, void, SizeType>;
  #elif defined(USE_BSR) 
    using MatrixType = KokkosSparse::Experimental::BsrMatrix<Scalar, Ordinal, ExecSpace, void, SizeType>;
  #else
  #endif



      // **Create Gauss-Seidel handle using HPCG's existing data structure**
    // using KernelHandle = KokkosKernels::Experimental::KokkosKernelsHandle<
    //     local_int_t,  // Index type (matches mtxIndL_d)
    //     local_int_t,  // Column indices type
    //     double,       // Value type
    //     ExecSpace,
    //     MemorySpace,
    //     MemorySpace>;    



 /*
    Kokkos::initialize(argc, argv);
    {
        constexpr int N = 160; // Matrix size

        using ExecSpace = Kokkos::DefaultExecutionSpace;
        using MemorySpace = ExecSpace::memory_space;
        using Layout = Kokkos::LayoutLeft;
        using Scalar = double;
        using Ordinal = int;
        using SizeType = int;

        using CRSMatrix = KokkosSparse::CrsMatrix<Scalar, Ordinal, ExecSpace, void, SizeType>;

        Kokkos::View<SizeType*> row_ptrs("row_ptrs", N + 1);
        Kokkos::View<Ordinal*> col_indices("col_indices", N);
        Kokkos::View<Scalar*> values("values", N);

        Kokkos::parallel_for("FillCSR", N, KOKKOS_LAMBDA(int i) {
            row_ptrs(i) = i;
            col_indices(i) = i;
            values(i) = 26.0;
        });
        
        auto h_row_ptrs = Kokkos::create_mirror_view(row_ptrs);
        Kokkos::deep_copy(h_row_ptrs, row_ptrs);
        h_row_ptrs(N) = N;
        Kokkos::deep_copy(row_ptrs, h_row_ptrs);

        CRSMatrix csr_matrix("CSR_Matrix", N, N, N, values, row_ptrs, col_indices);

        Kokkos::View<Scalar*> x("x", N);
        Kokkos::View<Scalar*> y("y", N);

        Kokkos::parallel_for("InitX", N, KOKKOS_LAMBDA(int i) {
            x(i) = 1.0;
            y(i) = 0.0;
        });

        Kokkos::Timer timer;
        KokkosSparse::spmv("N", 1.0, csr_matrix, x, 0.0, y);
        Kokkos::fence("CSR SpMV");
        double csr_time = timer.seconds();
        
        auto h_y = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
        std::cout << "CSR SpMV Result (y): ";
        for (int i = 0; i < N; i++) std::cout << h_y(i) << " ";
        std::cout << std::endl;
        
        // Compute GFLOPS for CSR SpMV
        double csr_gflops = (2.0 * N) / (csr_time * 1.0e9);
        std::cout << "CSR SpMV GFLOPS: " << csr_gflops << " GFLOPS" << std::endl;

        constexpr int block_size = 4;
        using BSRMatrix = KokkosSparse::Experimental::BsrMatrix<Scalar, Ordinal, ExecSpace, void, SizeType>;

        BSRMatrix bsr_matrix(csr_matrix, block_size);

        timer.reset();
        KokkosSparse::spmv("N", 1.0, bsr_matrix, x, 0.0, y);
        Kokkos::fence("BSR SpMV");
        double bsr_time = timer.seconds();

        h_y = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
        std::cout << "BSR SpMV Result (y): ";
        for (int i = 0; i < N; i++) std::cout << h_y(i) << " ";
        std::cout << std::endl;
        
        // Compute GFLOPS for BSR SpMV
        double bsr_gflops = (2.0 * N) / (bsr_time * 1.0e9);
        std::cout << "BSR SpMV GFLOPS: " << bsr_gflops << " GFLOPS" << std::endl;
    }
    Kokkos::finalize();
    return 0;
   */



  /*
  
#include <Kokkos_Core.hpp>
#include <KokkosSparse_gauss_seidel_handle.hpp>
#include <KokkosSparse_gauss_seidel.hpp>
#include <KokkosSparse_CrsMatrix.hpp>
  
   Kokkos::initialize(argc, argv);
    {
        using Scalar      = double;
        using Ordinal     = int;
        using ExecSpace   = Kokkos::DefaultExecutionSpace;
        using MemorySpace = typename ExecSpace::memory_space;

        // Define CRS matrix and vector types
        using RowMapType  = Kokkos::View<size_t*,   MemorySpace>;
        using EntriesType = Kokkos::View<Ordinal*,  MemorySpace>;
        using ValuesType  = Kokkos::View<Scalar*,   MemorySpace>;
        using VectorType  = Kokkos::View<Scalar*,   MemorySpace>;

        const int N   = 64;  // Rows (and columns, since it's square)
        const int nnz = 27;  // Non-zeros
        const int num_sweeps = 3;

        RowMapType  row_map("row_map", N + 1);
        EntriesType entries("entries", nnz);
        ValuesType  values("values",   nnz);
        VectorType  x("x", N);
        VectorType  b("b", N);

        // Example initialization
        Kokkos::parallel_for("InitVectors", N, KOKKOS_LAMBDA(const int i) {
            x(i) = 0.0;  // Initial guess
            b(i) = 1.0;  // Right-hand side
        });

        // Populate row_map, entries, values with matrix data here...
        
        // Create the Gauss-Seidel handle
        using KernelHandle = KokkosKernels::Experimental::KokkosKernelsHandle<
            typename RowMapType::const_value_type,  // Usually size_t
            typename EntriesType::const_value_type, // Usually int
            typename ValuesType::value_type,        // double
            ExecSpace,
            MemorySpace,
            MemorySpace>;

        KernelHandle kh;
        kh.create_gs_handle(KokkosSparse::GS_DEFAULT);

        bool is_symmetric = true;

        // Start timer for symbolic and numeric phases
        Kokkos::Timer timer;
        
        // 1) Symbolic: analyze structure
        KokkosSparse::Experimental::gauss_seidel_symbolic(
            ExecSpace(), &kh, N, N, row_map, entries, is_symmetric);

        // 2) Numeric: incorporate values
        KokkosSparse::Experimental::gauss_seidel_numeric(
            ExecSpace(), &kh, N, N, row_map, entries, values, is_symmetric);

        double init_time = timer.seconds();
        
        // Start solving phase timing
        timer.reset();

        // 3) Apply Gauss-Seidel
        for (int sweep = 0; sweep < num_sweeps; ++sweep) {
            KokkosSparse::Experimental::gauss_seidel_numeric(
                ExecSpace(), &kh, N, N, row_map, entries, values, is_symmetric);
        }

        double solve_time = timer.seconds();

        // Compute GFLOPS: (2 * nnz * num_sweeps) / time (in Giga)
        double flops = 2.0 * nnz * num_sweeps;
        double gflops = (flops / solve_time) / 1.0e9;

        // Destroy handle
        kh.destroy_gs_handle();

        // Output Results
        std::cout << "=== Gauss-Seidel Execution Results ===\n";
        std::cout << "Initialization Time: " << init_time << " s\n";
        std::cout << "Solve Time: " << solve_time << " s\n";
        std::cout << "GFLOPS: " << gflops << "\n";

        // Display the final solution vector
        auto h_x = Kokkos::create_mirror_view(x);
        Kokkos::deep_copy(h_x, x);

        std::cout << "Final x values: ";
        for (int i = 0; i < N; ++i) {
            std::cout << h_x(i) << " ";
        }
        std::cout << std::endl;
    }
    Kokkos::finalize();
    return 0;
  */

#endif