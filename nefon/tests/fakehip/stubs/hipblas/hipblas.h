#pragma once
// minimal stub so that the engine's kernel files compile without the hipBLAS package (device code never calls it)
typedef void* hipblasHandle_t; typedef int hipblasStatus_t; typedef int hipblasOperation_t; typedef int hipblasComputeType_t; typedef int hipblasMath_t; typedef unsigned hipblasGemmFlags_t;
enum { HIPBLAS_STATUS_SUCCESS = 0, HIPBLAS_OP_N = 111, HIPBLAS_OP_T = 112, HIPBLAS_COMPUTE_16F = 0, HIPBLAS_COMPUTE_32F = 1, HIPBLAS_DEFAULT_MATH = 0, HIPBLAS_GEMM_DEFAULT = 0 };
template <class... A> inline hipblasStatus_t hipblasGemmEx(A...) { return 0; }
template <class... A> inline hipblasStatus_t hipblasGemmStridedBatchedEx(A...) { return 0; }
template <class... A> inline hipblasStatus_t hipblasCreate(A...) { return 0; }
template <class... A> inline hipblasStatus_t hipblasDestroy(A...) { return 0; }
template <class... A> inline hipblasStatus_t hipblasSetStream(A...) { return 0; }
template <class... A> inline hipblasStatus_t hipblasSetMathMode(A...) { return 0; }
template <class... A> inline hipblasStatus_t hipblasSetWorkspace(A...) { return 0; }
