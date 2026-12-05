UNAME_S := $(shell uname -s)
NVCC := $(shell command -v nvcc 2>/dev/null)
CUDA_SM := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .' | sed 's/^/sm_/')
CUDA_ARCH := $(if $(filter sm_%,$(CUDA_SM)),$(CUDA_SM),native)

.PHONY: all metal cuda verify bench clean

all:
ifeq ($(UNAME_S),Darwin)
	$(MAKE) metal
else ifneq ($(NVCC),)
	$(MAKE) cuda
endif

metal: bin/pa_unified_cavity bin/pa_metal_engine bin/pa_softspace_v2

bin/pa_metal_engine: src/pa_metal_engine.mm
	@mkdir -p bin
	clang++ -std=c++17 -O3 -Wall -Wextra -Werror -ObjC++ -fobjc-arc -framework Metal -framework Foundation src/pa_metal_engine.mm -o bin/pa_metal_engine

bin/pa_softspace_v2: src/pa_softspace_v2.mm
	@mkdir -p bin
	clang++ -std=c++17 -O3 -Wall -Wextra -Werror -ObjC++ -fobjc-arc -framework Metal -framework Foundation src/pa_softspace_v2.mm -o bin/pa_softspace_v2

bin/pa_unified_cavity: src/pa_unified_cavity.mm src/pa_pass_h_tables.h
	@mkdir -p bin
	clang++ -std=c++17 -O3 -Wall -Wextra -Werror -ObjC++ -fobjc-arc -framework Metal -framework Foundation src/pa_unified_cavity.mm -o bin/pa_unified_cavity

cuda: bin/pa_unified_cavity_cuda bin/pa_cuda_engine bin/pa_softspace_v2_cuda

bin/pa_cuda_engine: src/pa_cuda_engine.cu
	@mkdir -p bin
	nvcc -std=c++17 -O3 -arch=$(CUDA_ARCH) src/pa_cuda_engine.cu -o bin/pa_cuda_engine

bin/pa_softspace_v2_cuda: src/pa_softspace_v2.cu
	@mkdir -p bin
	nvcc -std=c++17 -O3 -arch=$(CUDA_ARCH) src/pa_softspace_v2.cu -o bin/pa_softspace_v2_cuda

bin/pa_unified_cavity_cuda: src/pa_unified_cavity.cu src/pa_pass_h_tables.h
	@mkdir -p bin
	nvcc -std=c++17 -O3 -arch=$(CUDA_ARCH) -Xcompiler -pthread src/pa_unified_cavity.cu -o bin/pa_unified_cavity_cuda

verify: all
	python3 src/pa_cpu_ref.py --self-test
	./bin/pa bench

bench: all
	./bin/pa bench

clean:
	rm -f bin/pa_unified_cavity bin/pa_unified_cavity_cuda bin/pa_metal_engine bin/pa_softspace_v2 bin/pa_cuda_engine bin/pa_softspace_v2_cuda
