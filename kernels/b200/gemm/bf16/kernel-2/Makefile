.PHONY: profile

SRC := kernel.cu
OUT := out/out
CMD := ./out/out


UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    DOCKER_IMAGE := nvidia/cuda:13.2.0-devel-ubuntu24.04
    CMD_PREFIX := docker run --rm --platform linux/amd64 -v $(shell git -C $(PWD) rev-parse --show-toplevel):/code -w /code/kernels/b200/gemm/bf16/kernel-2 $(DOCKER_IMAGE)
    ROOT := /code
else
    CMD_PREFIX :=
    ifdef MODAL_ENVIRONMENT
        ROOT := /code
    else
        ROOT := $(shell git -C $(PWD) rev-parse --show-toplevel)
    endif
endif


NVCCFLAGS += -I$(ROOT)/benchmark/profile
NVCCFLAGS += -I$(ROOT)/benchmark
NVCCFLAGS += -lnvidia-ml

profile:
	modal run main.py --mode profile

include ../common.mk
