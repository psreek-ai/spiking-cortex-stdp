CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17

.PHONY: all run clean

all: cortex_sim

cortex_sim: cortex_sim.cpp
	$(CXX) $(CXXFLAGS) cortex_sim.cpp -o cortex_sim

run: cortex_sim
	./cortex_sim

clean:
	rm -f cortex_sim
