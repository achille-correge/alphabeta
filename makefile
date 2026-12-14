# Define the compiler
CC = gcc

# Define the compiler flags (-march=native already enables AVX2/FMA where available)
CFLAGS = -Wall -Iinclude -march=native -O3 -flto

# Optional: directory of the NNUE files, e.g. make NNUE_DIR=$(PWD)/nn/models/nnue/bin/
# (defaults to /usr/local/share/felabot/, see include/nnue/nnue_eval.h)
ifdef NNUE_DIR
CFLAGS += -DNNUE_DIR='"$(NNUE_DIR)"'
endif

# Extra flags, used by the pgo target
CFLAGS += $(PGO_FLAGS)

LDFLAGS =
LDLIBS = -lm

# Define the source files
SRCS = $(filter-out src/make_magic.c src/make_zobrist.c, $(wildcard src/*.c))
NNUE_SRCS = $(wildcard src/nnue/*.c)

# Define the object files directory
OBJ_DIR = builds/object_files

# Define the object files
OBJS = $(patsubst src/%.c, $(OBJ_DIR)/%.o, $(SRCS)) \
       $(patsubst src/%.c,$(OBJ_DIR)/%.o,$(NNUE_SRCS))

# Define the output directory and executable name
BUILD_DIR = builds
EXECUTABLE = $(BUILD_DIR)/felabot_2.2.3_nnue_v6

# Define the default target
all: $(EXECUTABLE)

# Rule to create the output directories if they don't exist
$(BUILD_DIR) $(OBJ_DIR):
	mkdir -p $@

# Rule to link the object files into the executable
$(EXECUTABLE): $(OBJS) | $(BUILD_DIR) $(OBJ_DIR)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

# Rule to compile the source files into object files
$(OBJ_DIR)/%.o: src/%.c | $(OBJ_DIR)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

# Rule to clean up the build artifacts
clean:
	rm -f $(OBJS) $(EXECUTABLE)

# Rule to remove the output directories and all build artifacts
distclean: clean
	rmdir $(OBJ_DIR) $(BUILD_DIR)

# Profile-guided build: instrument, run the bench, rebuild with the profile (~+2.5% nps)
PGO_DIR = $(abspath $(BUILD_DIR)/pgo_profile)
pgo:
	rm -rf $(PGO_DIR)
	$(MAKE) clean
	$(MAKE) PGO_FLAGS="-fprofile-generate -fprofile-dir=$(PGO_DIR)"
	printf 'bench 6\nquit\n' | $(abspath $(EXECUTABLE)) > /dev/null 2>&1
	$(MAKE) clean
	$(MAKE) PGO_FLAGS="-fprofile-use -fprofile-dir=$(PGO_DIR) -fprofile-partial-training"

# Define the debug target
debug: CFLAGS += -g
debug: $(EXECUTABLE)

# Phony targets to avoid conflicts with files of the same name
.PHONY: all clean distclean debug pgo