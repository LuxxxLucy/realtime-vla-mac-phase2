# realtime-vla-mac-impl
#
# Pure Objective-C core + plain-C bench lib. No C++.
# Each Pi0* component preloads its `MLModel` instances per engine
# (ANE / GPU / CPU) on first use; the engine is selected at call time.

BUILD   ?= build
CC      ?= clang

ARCH    := -arch arm64
OPT     := -O3 -DNDEBUG
WARN    := -Wall -Wextra -Wno-unused-parameter -Wno-deprecated-declarations
INCL    := -Iinclude -Iinclude/pi0
FRAMEWORKS := -framework Foundation -framework CoreML -framework Accelerate

CFLAGS   := $(ARCH) $(OPT) $(WARN) $(INCL) -std=c11
MFLAGS   := $(ARCH) $(OPT) $(WARN) $(INCL) -fobjc-arc -fmodules -std=c11

M_SRCS   := $(wildcard src/*.m)
C_SRCS   := $(wildcard src/*.c)

M_OBJS   := $(M_SRCS:src/%.m=$(BUILD)/%.o)
C_OBJS   := $(C_SRCS:src/%.c=$(BUILD)/%.o)
OBJS     := $(M_OBJS) $(C_OBJS)
DEPS     := $(OBJS:.o=.d)

BIN := $(BUILD)/pi0_cli

.PHONY: all clean
all: $(BIN)

$(BIN): $(OBJS)
	$(CC) $(ARCH) -o $@ $^ $(FRAMEWORKS)

$(BUILD)/%.o: src/%.m | $(BUILD)
	$(CC) $(MFLAGS) -MMD -c -o $@ $<

$(BUILD)/%.o: src/%.c | $(BUILD)
	$(CC) $(CFLAGS) -MMD -c -o $@ $<

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)

-include $(DEPS)
