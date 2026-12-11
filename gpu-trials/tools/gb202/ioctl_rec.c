/*
 * LD_PRELOAD recorder for ioctls on /dev/nvidia* (580.178.04 escape layouts; nvrec.py decodes and diffs).
 *
 *   gcc -shared -fPIC -O2 -Wall -Wextra -Werror -o ioctl_rec.so ioctl_rec.c
 *   LD_PRELOAD=./ioctl_rec.so NVREC_OUT=/tmp/rec.txt nvidia-smi ...
 *
 * NVREC_OUT unset: plain pass-through. NVREC_MATCH: path prefix of the fds to record (default /dev/nvidia).
 * No libdl: the real call is the ioctl syscall itself. User memory is read with process_vm_readv, so a bad
 * pointer is logged as empty instead of crashing the caller. One line per call, written when it returns:
 *
 *   NVREC1 pid= tid= seq= t= dt= fd= node= req=<hex> esc=<hex|none> xfer=0|1 ret= errno= asz=<arg size>
 *          a0=<arg before> a1=<arg after> psz=<params size> p0=<params before> p1=<params after>
 *
 * a and p hold at most the first 64 bytes, hex, "-" when empty. esc/asz/a describe the inner call of an
 * NV_ESC_IOCTL_XFER_CMD (xfer=1). p is set for NV_ESC_RM_CONTROL (NVOS54) and NV_ESC_RM_ALLOC (NVOS21/64).
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#define NV_IOCTL_MAGIC 'F'
#define NV_ESC_IOCTL_XFER_CMD (200 + 11)
#define NV_ESC_RM_CONTROL 0x2a
#define NV_ESC_RM_ALLOC 0x2b
#define SHOW 64

static int out_fd = -1;
static const char *match = "/dev/nvidia";
static size_t match_len;
static unsigned seq;

__attribute__((constructor)) static void nvrec_init(void)
{
    const char *out = getenv("NVREC_OUT");
    const char *m = getenv("NVREC_MATCH");

    if (m && *m)
        match = m;
    match_len = strlen(match);
    if (out && *out)
        out_fd = open(out, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
}

static size_t peek(void *dst, uintptr_t src, size_t n)
{
    struct iovec l = { dst, n }, r = { (void *)src, n };
    ssize_t got;

    if (!src || !n)
        return 0;
    got = process_vm_readv(getpid(), &l, 1, &r, 1, 0);
    return got > 0 ? (size_t)got : 0;
}

static void hex(char *p, const unsigned char *b, size_t n)
{
    static const char d[] = "0123456789abcdef";
    size_t i;

    if (!n)
        *p++ = '-';
    for (i = 0; i < n; i++) {
        *p++ = d[b[i] >> 4];
        *p++ = d[b[i] & 15];
    }
    *p = 0;
}

/* Node name for a recorded fd ("/dev/" stripped), or 0 when the fd is not one to record. */
static int node_of(int fd, char *node, size_t len)
{
    char link[64], path[256];
    ssize_t n;
    size_t i;

    snprintf(link, sizeof(link), "/proc/self/fd/%d", fd);
    n = readlink(link, path, sizeof(path) - 1);
    if (n <= 0)
        return 0;
    path[n] = 0;
    if (strncmp(path, match, match_len) != 0)
        return 0;
    snprintf(node, len, "%s", strncmp(path, "/dev/", 5) == 0 ? path + 5 : path + (path[0] == '/'));
    for (i = 0; node[i]; i++)
        if (node[i] == ' ')
            node[i] = '_';
    return 1;
}

static uint32_t u32_at(const unsigned char *b, size_t got, size_t off)
{
    uint32_t v = 0;

    if (off + 4 <= got)
        memcpy(&v, b + off, 4);
    return v;
}

static uint64_t u64_at(const unsigned char *b, size_t got, size_t off)
{
    uint64_t v = 0;

    if (off + 8 <= got)
        memcpy(&v, b + off, 8);
    return v;
}

int ioctl(int fd, unsigned long req, ...)
{
    unsigned char a0[SHOW], a1[SHOW], p0[SHOW], p1[SHOW], x[16];
    char node[256], esc[8], ha0[2 * SHOW + 2], ha1[2 * SHOW + 2], hp0[2 * SHOW + 2], hp1[2 * SHOW + 2];
    char line[1024];
    struct timespec t0, t1;
    unsigned nr, asz = 0, psz = 0, my_seq;
    uintptr_t arg, pptr = 0;
    size_t na0 = 0, na1 = 0, np0 = 0, np1 = 0;
    int xfer = 0, err, len;
    void *user;
    long ret;
    va_list ap;

    va_start(ap, req);
    user = va_arg(ap, void *);
    va_end(ap);

    if (out_fd < 0 || !node_of(fd, node, sizeof(node)))
        return (int)syscall(SYS_ioctl, fd, req, user);
    arg = (uintptr_t)user;

    my_seq = __atomic_add_fetch(&seq, 1, __ATOMIC_RELAXED);
    nr = req & 0xff;
    snprintf(esc, sizeof(esc), "none");
    if (((req >> 8) & 0xff) == NV_IOCTL_MAGIC) {
        asz = (req >> 16) & 0x3fff;
        if (nr == NV_ESC_IOCTL_XFER_CMD && peek(x, arg, sizeof(x)) == sizeof(x)) {
            nr = u32_at(x, sizeof(x), 0);
            asz = u32_at(x, sizeof(x), 4);
            arg = (uintptr_t)u64_at(x, sizeof(x), 8);
            xfer = 1;
        }
        snprintf(esc, sizeof(esc), "%02x", nr & 0xffff);
        na0 = peek(a0, arg, asz < SHOW ? asz : SHOW);
        if (nr == NV_ESC_RM_CONTROL || (nr == NV_ESC_RM_ALLOC && asz == 32)) {
            pptr = (uintptr_t)u64_at(a0, na0, 16);
            psz = u32_at(a0, na0, 24);
        } else if (nr == NV_ESC_RM_ALLOC && asz >= 48) {
            pptr = (uintptr_t)u64_at(a0, na0, 16);
            psz = u32_at(a0, na0, 32);
        }
        np0 = peek(p0, pptr, psz < SHOW ? psz : SHOW);
    }

    clock_gettime(CLOCK_MONOTONIC, &t0);
    ret = syscall(SYS_ioctl, fd, req, user);
    err = errno;
    clock_gettime(CLOCK_MONOTONIC, &t1);

    na1 = peek(a1, arg, na0);
    np1 = peek(p1, pptr, np0);
    hex(ha0, a0, na0);
    hex(ha1, a1, na1);
    hex(hp0, p0, np0);
    hex(hp1, p1, np1);
    if (t1.tv_nsec < t0.tv_nsec) {
        t1.tv_nsec += 1000000000L;
        t1.tv_sec--;
    }
    len = snprintf(line, sizeof(line),
                   "NVREC1 pid=%d tid=%ld seq=%u t=%ld.%06ld dt=%ld.%06ld fd=%d node=%s req=%lx esc=%s xfer=%d "
                   "ret=%ld errno=%d asz=%u a0=%s a1=%s psz=%u p0=%s p1=%s\n",
                   (int)getpid(), (long)syscall(SYS_gettid), my_seq, (long)t0.tv_sec, t0.tv_nsec / 1000,
                   (long)(t1.tv_sec - t0.tv_sec), (t1.tv_nsec - t0.tv_nsec) / 1000, fd, node, req, esc, xfer,
                   ret, ret < 0 ? err : 0, asz, ha0, ha1, psz, hp0, hp1);
    if (len > 0 && (size_t)len < sizeof(line) && write(out_fd, line, (size_t)len) < 0)
        out_fd = -1;
    errno = err;
    return (int)ret;
}
