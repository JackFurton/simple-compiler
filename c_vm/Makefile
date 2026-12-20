CC ?= clang
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Werror
LDFLAGS ?= -lm

TARGET = lang_vm
SRC = lang_vm.c

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) $(SRC) -o $(TARGET) $(LDFLAGS)

asan: $(SRC)
	$(CC) -O1 -g -std=c11 -Wall -Wextra -Werror -fsanitize=address $(SRC) -o $(TARGET)_asan $(LDFLAGS)

clean:
	rm -f $(TARGET) $(TARGET)_asan

.PHONY: all asan clean
