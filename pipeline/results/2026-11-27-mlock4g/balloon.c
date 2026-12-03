// lock MB megabytes of memory (as root) until killed: a 4 GB Pi on this 8 GB board
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
int main(int argc, char **argv) {
    size_t n = (size_t)atol(argv[1]) << 20;
    char *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED || mlock(p, n) != 0) { perror("balloon"); return 1; }
    memset(p, 1, n);
    printf("locked %zu MB\n", n >> 20); fflush(stdout);
    pause();
    return 0;
}
