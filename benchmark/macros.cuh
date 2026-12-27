#pragma once

#include <cstdlib>
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>
//#include <cudnn_frontend.h>
#include <iostream>
#include <nvml.h>

#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error in " << __FILE__ << " line " << __LINE__ << ": " \
                      << cudaGetErrorName(err) << " - " << cudaGetErrorString(err) << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

#define CHECK_CUBLAS(call) \
    do { \
        cublasStatus_t status = call; \
        if (status != CUBLAS_STATUS_SUCCESS) { \
            std::cerr << "cuBLAS error in " << __FILE__ << " line " << __LINE__ << ": " \
                      << cublasGetStatusName(status) << " - " << cublasGetStatusString(status) << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

#define CHECK_CUDNN(...) \
    do { \
        cudnnStatus_t status_ = (__VA_ARGS__); \
        if (status_ != CUDNN_STATUS_SUCCESS) { \
            std::cerr << "cuDNN error in " << __FILE__ << " line " << __LINE__ \
                      << ": " << cudnnGetErrorString(status_) << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

#define CHECK_CUDNN_FE(...) \
    do { \
        cudnn_frontend::error_t err_ = (__VA_ARGS__); \
        if (err_.is_bad()) { \
            std::cerr << "cudnn_frontend error in " << __FILE__ << " line " \
                      << __LINE__ << ": " << err_.get_message() << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

#define CHECK_CU(call) \
    do { \
        CUresult err = call; \
        if (err != CUDA_SUCCESS) { \
            const char* err_name = nullptr; \
            const char* err_str = nullptr; \
            cuGetErrorName(err, &err_name); \
            cuGetErrorString(err, &err_str); \
            std::cerr << "CUDA Driver API error in " << __FILE__ << " line " << __LINE__ << ": " \
                      << err_name << " - " << err_str << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

#define CHECK_NVML(call) \
    do { \
        nvmlReturn_t err = call; \
        if (err != NVML_SUCCESS) { \
            std::cerr << "NVML error in " << __FILE__ << " line " << __LINE__ << ": " \
                      << nvmlErrorString(err) << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while(0)
