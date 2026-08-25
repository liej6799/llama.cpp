#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#define APUSYS_MAGICNO 'A'
#define MDW_HS_IOCTL_OP_BASIC 0
#define MDW_MEM_IOCTL_ALLOC 0
#define MDW_MEM_TYPE_MAIN 0

struct mdw_hs_in {
    uint32_t op;
    uint64_t flags;
    uint32_t type;
};

struct mdw_hs_out_basic {
    uint64_t version;
    uint64_t dev_bitmask;
    uint64_t mem_bitmask;
    uint64_t flags;
    uint32_t meta_size;
    uint32_t reserved;
};

struct mdw_hs_out_dev {
    uint32_t type;
    uint32_t num;
    char meta[32];
};

union mdw_hs_args {
    struct mdw_hs_in in;
    struct mdw_hs_out_basic out;
    struct mdw_hs_out_dev dev;
};

struct mdw_mem_in {
    uint32_t op;
    uint64_t flags;
    union {
        struct {
            uint32_t type;
            uint32_t size;
            uint32_t align;
            uint64_t flags;
        } alloc;
        struct {
            uint64_t handle;
        } free;
    };
};

struct mdw_mem_out {
    union {
        struct {
            uint64_t handle;
        } alloc;
    };
};

union mdw_mem_args {
    struct mdw_mem_in in;
    struct mdw_mem_out out;
};

#define APU_MDW_IOCTL_HANDSHAKE _IOWR(APUSYS_MAGICNO, 32, union mdw_hs_args)
#define APU_MDW_IOCTL_MEM _IOWR(APUSYS_MAGICNO, 33, union mdw_mem_args)

int main(void) {
    union mdw_hs_args args = {0};
    int fd = open("/dev/apusys", O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        fprintf(stderr, "open /dev/apusys: %s\n", strerror(errno));
        return 1;
    }

    args.in.op = MDW_HS_IOCTL_OP_BASIC;
    if (ioctl(fd, APU_MDW_IOCTL_HANDSHAKE, &args) < 0) {
        fprintf(stderr, "APUSYS handshake ioctl 0x%lx: %s\n",
                (unsigned long)APU_MDW_IOCTL_HANDSHAKE, strerror(errno));
        close(fd);
        return 2;
    }

    printf("APUSYS direct handshake succeeded\n");
    printf("version=0x%llx devices=0x%llx memories=0x%llx flags=0x%llx meta_size=%u\n",
           (unsigned long long)args.out.version,
           (unsigned long long)args.out.dev_bitmask,
           (unsigned long long)args.out.mem_bitmask,
           (unsigned long long)args.out.flags,
           args.out.meta_size);
    for (uint32_t type = 0; type < 8; ++type) {
        memset(&args, 0, sizeof(args));
        args.in.op = 1;  // MDW_HS_IOCTL_OP_DEV
        args.in.type = type;
        if (ioctl(fd, APU_MDW_IOCTL_HANDSHAKE, &args) == 0 && args.dev.num != 0) {
            printf("device type=%u instances=%u meta=", args.dev.type, args.dev.num);
            for (size_t i = 0; i < sizeof(args.dev.meta); ++i) {
                printf("%02x", (unsigned char)args.dev.meta[i]);
            }
            putchar('\n');
        }
    }

    union mdw_mem_args mem = {0};
    mem.in.op = MDW_MEM_IOCTL_ALLOC;
    mem.in.alloc.type = MDW_MEM_TYPE_MAIN;
    mem.in.alloc.size = 4096;
    mem.in.alloc.align = 4096;
    if (ioctl(fd, APU_MDW_IOCTL_MEM, &mem) < 0) {
        fprintf(stderr, "APUSYS direct DMA allocation: %s\n", strerror(errno));
        close(fd);
        return 3;
    }
    printf("APUSYS direct 4 KiB DMA allocation handle=0x%llx\n",
           (unsigned long long)mem.out.alloc.handle);

    puts("APUSYS direct DMA allocation will be released when this session closes");
    close(fd);
    return 0;
}
