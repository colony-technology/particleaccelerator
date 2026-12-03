UNAME_S := $(shell uname -s)
NVCC := $(shell command -v nvcc 2>/dev/null)

.PHONY: all metal cuda verify bench clean

all:
ifeq ($(UNAME_S),Darwin)
	$(MAKE) metal
else ifneq ($(NVCC),)
	$(MAKE) cuda
endif

metal: bin/pa_metal_engine

bin/pa_metal_engine: src/pa_metal_engine.mm
	@mkdir -p bin
	clang++ -std=c++17 -O3 -Wall -Wextra -Werror -ObjC++ -fobjc-arc -framework Metal -framework Foundation src/pa_metal_engine.mm -o bin/pa_metal_engine

cuda: bin/pa_cuda_engine

bin/pa_cuda_engine: src/pa_cuda_engine.cu
	@mkdir -p bin
	nvcc -std=c++17 -O3 src/pa_cuda_engine.cu -o bin/pa_cuda_engine

verify: all
	python3 src/pa_cpu_ref.py --self-test

bench: all
	python3 bench/prove_optimal.py

clean:
	rm -f bin/pa_metal_engine bin/pa_cuda_engine
