SRC := kernel.cu
OUT := out/out
CMD := ./out/out

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    DOCKER_IMAGE := nvidia/cuda:13.2.0-devel-ubuntu24.04
    CMD_PREFIX := docker run --rm --platform linux/amd64 -v $(shell git -C $(PWD) rev-parse --show-toplevel):/root -w /root/kernels/b200/gemm/bf16/kernel-1 $(DOCKER_IMAGE)
else
    CMD_PREFIX :=
endif

include ../common.mk
