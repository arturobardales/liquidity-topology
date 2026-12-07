# Build the C++ programs of the owner pipeline and the hourly bins into bin/.
#
# Inputs:  a conda-style prefix holding Arrow and Parquet, plus Boost and Eigen headers
# Outputs: bin/<program> for each target
# Usage:   make [PREFIX=<prefix>] [BOOST_INC=<dir>] [EIGEN_INC=<dir>] [ARROW_PREFIX=<prefix>]
#               all features_score
# Run by:  run_all.sh (all, stages 02 and 04) and
#          03_owners_classifier/05_classifier_score_cluster_cpp.sh (features_score)
#
# PREFIX defaults to CONDA_PREFIX. The other three default to the include dir or the prefix.
# features_score compiles ../model/catboost_model.cpp in with -DWITH_MODEL. Every program includes
# common.hpp.

# --- Paths ---
PREFIX ?= $(CONDA_PREFIX)
BOOST_INC ?= $(PREFIX)/include
EIGEN_INC ?= $(PREFIX)/include
ARROW_PREFIX ?= $(PREFIX)

# --- Flags and programs ---
BIN_DIR := bin
CXXFLAGS := -O3 -march=native -std=c++20 -fopenmp -I$(ARROW_PREFIX)/include -I$(BOOST_INC) -I$(EIGEN_INC) -Wno-deprecated-declarations
LDFLAGS := -L$(ARROW_PREFIX)/lib -Wl,-rpath,$(ARROW_PREFIX)/lib -larrow -lparquet -larrow_compute
PROGRAMS := encode graph graph_all features cluster owner_apply bins
TARGETS := $(addprefix $(BIN_DIR)/,$(PROGRAMS))

# --- Rules ---
.PHONY: all clean $(PROGRAMS) features_score
all: $(PROGRAMS)

$(PROGRAMS): %: $(BIN_DIR)/%
features_score: $(BIN_DIR)/features_score

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/%: %.cpp common.hpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/features_score: features.cpp common.hpp ../model/catboost_model.cpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) -DWITH_MODEL features.cpp -o $@ $(LDFLAGS)

# --- Clean ---
clean:
	rm -rf $(BIN_DIR)
