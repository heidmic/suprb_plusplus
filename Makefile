# Fallback build without CMake:  make && make test
CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wpedantic -ffp-contract=off
CPPFLAGS += -Iinclude
LDLIBS   += -pthread
BUILD    := build

SRC  := $(wildcard src/*.cpp)
OBJ  := $(patsubst src/%.cpp,$(BUILD)/%.o,$(SRC))
LIB  := $(BUILD)/libsuprb.a

all: $(LIB) $(BUILD)/suprb_example $(BUILD)/suprb_predict $(BUILD)/test_suprb $(BUILD)/test_components $(BUILD)/test_categorical $(BUILD)/test_rs $(BUILD)/test_budget

# -MMD -MP: also rebuild objects when an included header changes.
$(BUILD)/%.o: src/%.cpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

-include $(OBJ:.o=.d)

$(LIB): $(OBJ)
	$(AR) rcs $@ $^

$(BUILD)/suprb_example: examples/suprb_example.cpp $(LIB)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LIB) -o $@ $(LDLIBS)

$(BUILD)/suprb_predict: examples/suprb_predict.cpp $(LIB)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LIB) -o $@ $(LDLIBS)

$(BUILD)/test_suprb: tests/test_suprb.cpp $(LIB)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -DSUPRB_TEST_DATA_DIR='"tests/data"' $< $(LIB) -o $@ $(LDLIBS)

$(BUILD)/test_components: tests/test_components.cpp $(LIB)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LIB) -o $@ $(LDLIBS)

$(BUILD)/test_categorical: tests/test_categorical.cpp $(LIB)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LIB) -o $@ $(LDLIBS)

$(BUILD)/test_rs: tests/test_rs.cpp $(LIB)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LIB) -o $@ $(LDLIBS)

$(BUILD)/test_budget: tests/test_budget.cpp $(LIB)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LIB) -o $@ $(LDLIBS)

test: $(BUILD)/test_suprb $(BUILD)/test_components $(BUILD)/test_categorical $(BUILD)/test_rs $(BUILD)/test_budget
	$(BUILD)/test_suprb
	$(BUILD)/test_components
	$(BUILD)/test_categorical
	$(BUILD)/test_rs
	$(BUILD)/test_budget

# Line coverage (needs gcovr): make coverage
coverage: clean
	$(MAKE) test CXXFLAGS="-std=c++17 -O0 -g -ffp-contract=off --coverage -fprofile-update=atomic" LDLIBS="-pthread --coverage"
	gcovr -r . --filter src/ --filter include/ --txt

$(BUILD):
	mkdir -p $(BUILD)

clean:
	rm -rf $(BUILD)

.PHONY: all test clean coverage
