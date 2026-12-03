CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wpedantic -Icore/include
BUILD_DIR := build

CORE_SRCS := \
	core/src/hardware_abstraction.cpp \
	core/src/world_model.cpp \
	core/src/safety_supervisor.cpp \
	core/src/follow_me.cpp \
	core/src/coverage_planner.cpp \
	core/src/task_manager.cpp \
	core/src/protocol.cpp

CORE_OBJS := $(patsubst core/src/%.cpp,$(BUILD_DIR)/%.o,$(CORE_SRCS))

.PHONY: all test test-cpp test-py demo clean

all: $(BUILD_DIR)/agroadas_sim_demo $(BUILD_DIR)/agroadas_core_tests

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: core/src/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/agroadas_sim_demo: $(CORE_OBJS) simulation/sim_demo.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CORE_OBJS) simulation/sim_demo.cpp -o $@

$(BUILD_DIR)/agroadas_core_tests: $(CORE_OBJS) tests/cpp/test_core.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CORE_OBJS) tests/cpp/test_core.cpp -o $@

test-cpp: $(BUILD_DIR)/agroadas_core_tests
	./$(BUILD_DIR)/agroadas_core_tests

test-py:
	python3 -m pytest -q tests/python

test: test-cpp test-py

demo: $(BUILD_DIR)/agroadas_sim_demo
	./$(BUILD_DIR)/agroadas_sim_demo

clean:
	rm -rf $(BUILD_DIR)
