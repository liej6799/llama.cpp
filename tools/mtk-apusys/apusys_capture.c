#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/ptrace.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <unistd.h>

#define APUSYS_CMD_IOCTL 0xc0604122UL
#define APUSYS_MEM_IOCTL 0xc0284121UL
#define MAX_THREADS 256
#define MAX_SUBCMDS 64
#define MAX_CMDBUFS 64
#define MAX_MEMORIES 256

struct user_pt_regs_local {
    uint64_t regs[31];
    uint64_t sp;
    uint64_t pc;
    uint64_t pstate;
};

struct mdw_cmd_exec {
    uint64_t usr_id;
    uint64_t uid;
    uint32_t priority;
    uint32_t hardlimit;
    uint32_t softlimit;
    uint32_t power_save;
    uint32_t power_plcy;
    uint32_t power_dtime;
    uint32_t app_type;
    uint32_t flags;
    uint32_t num_subcmds;
    uint64_t subcmd_infos;
    uint64_t adj_matrix;
    uint64_t fence;
    uint64_t exec_infos;
};

struct mdw_cmd_in {
    uint32_t op;
    struct mdw_cmd_exec exec;
};

struct mdw_subcmd_info {
    uint32_t type;
    uint32_t suggest_time;
    uint32_t vlm_usage;
    uint32_t vlm_ctx_id;
    uint32_t vlm_force;
    uint32_t boost;
    uint32_t turbo_boost;
    uint32_t min_boost;
    uint32_t max_boost;
    uint32_t hse_en;
    uint32_t pack_id;
    uint32_t driver_time;
    uint32_t ip_time;
    uint32_t bw;
    uint32_t num_cmdbufs;
    uint64_t cmdbufs;
};

struct mdw_subcmd_cmdbuf {
    uint64_t handle;
    uint32_t size;
    uint32_t align;
    uint32_t direction;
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
            uint32_t size;
        } map;
        struct {
            uint64_t handle;
        } unmap;
    };
};

struct mdw_mem_out_map {
    uint32_t type;
    uint64_t device_va;
};

struct memory_record {
    uint64_t handle;
    uint64_t device_va;
    uint32_t size;
    uint32_t type;
};

struct traced_thread {
    pid_t tid;
    bool entering;
    bool memory_pending;
    uint32_t memory_op;
    uint32_t memory_type;
    uint32_t memory_size;
    uint64_t memory_handle;
    uint64_t memory_argument;
};

static struct traced_thread threads[MAX_THREADS];
static size_t thread_count;
static struct memory_record memories[MAX_MEMORIES];
static size_t memory_count;

static ssize_t read_remote(pid_t pid, uint64_t address, void *buffer, size_t size) {
    struct iovec local = {.iov_base = buffer, .iov_len = size};
    struct iovec remote = {.iov_base = (void *)(uintptr_t)address, .iov_len = size};
    return process_vm_readv(pid, &local, 1, &remote, 1, 0);
}

static int write_blob(const char *path, const void *data, size_t size) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    const unsigned char *cursor = data;
    size_t remaining = size;
    while (remaining != 0) {
        ssize_t written = write(fd, cursor, remaining);
        if (written <= 0) {
            close(fd);
            return -1;
        }
        cursor += written;
        remaining -= (size_t)written;
    }
    close(fd);
    return 0;
}

static struct traced_thread *get_thread(pid_t tid, bool create) {
    for (size_t i = 0; i < thread_count; ++i) {
        if (threads[i].tid == tid) return &threads[i];
    }
    if (!create || thread_count == MAX_THREADS) return NULL;
    threads[thread_count] = (struct traced_thread){.tid = tid, .entering = true};
    return &threads[thread_count++];
}

static int dump_fd(pid_t pid, uint64_t handle, uint32_t size, unsigned subcmd, unsigned index) {
    char source[128];
    char output[128];
    char link[256];
    snprintf(source, sizeof(source), "/proc/%d/fd/%" PRIu64, pid, handle);
    ssize_t link_size = readlink(source, link, sizeof(link) - 1);
    if (link_size >= 0) {
        link[link_size] = '\0';
    } else {
        strcpy(link, "unknown");
    }

    int fd = -1;
#if defined(SYS_pidfd_open) && defined(SYS_pidfd_getfd)
    int pidfd = (int)syscall(SYS_pidfd_open, pid, 0);
    if (pidfd >= 0) {
        fd = (int)syscall(SYS_pidfd_getfd, pidfd, (int)handle, 0);
        close(pidfd);
    }
#endif
    if (fd < 0) fd = open(source, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        fprintf(stderr, "  cannot duplicate handle=%" PRIu64 " (%s): %s\n",
                handle, link, strerror(errno));
        return -1;
    }
    void *mapping = mmap(NULL, size, PROT_READ, MAP_SHARED, fd, 0);
    if (mapping == MAP_FAILED) {
        fprintf(stderr, "  cannot map handle=%" PRIu64 " (%s): %s\n",
                handle, link, strerror(errno));
        close(fd);
        return -1;
    }

    snprintf(output, sizeof(output), "/tmp/apusys-capture-sc%u-cb%u-h%" PRIu64 ".bin",
             subcmd, index, handle);
    int out = open(output, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (out < 0 || write(out, mapping, size) != (ssize_t)size) {
        fprintf(stderr, "  cannot write %s: %s\n", output, strerror(errno));
        if (out >= 0) close(out);
        munmap(mapping, size);
        close(fd);
        return -1;
    }
    close(out);
    munmap(mapping, size);
    close(fd);
    printf("  dumped %s (%s, %u bytes)\n", output, link, size);
    return 0;
}

static void record_memory(uint64_t handle, uint64_t device_va, uint32_t size, uint32_t type) {
    for (size_t i = 0; i < memory_count; ++i) {
        if (memories[i].handle == handle) {
            memories[i] = (struct memory_record){handle, device_va, size, type};
            return;
        }
    }
    if (memory_count < MAX_MEMORIES) {
        memories[memory_count++] = (struct memory_record){handle, device_va, size, type};
    }
}

static void memory_ioctl_enter(pid_t pid, struct traced_thread *thread, uint64_t address) {
    struct mdw_mem_in input;
    memset(&input, 0, sizeof(input));
    if (read_remote(pid, address, &input, sizeof(input)) != (ssize_t)sizeof(input)) return;
    thread->memory_pending = true;
    thread->memory_op = input.op;
    thread->memory_argument = address;
    if (input.op == 0) {
        thread->memory_type = input.alloc.type;
        thread->memory_size = input.alloc.size;
        thread->memory_handle = 0;
    } else if (input.op == 2) {
        thread->memory_type = 0;
        thread->memory_size = input.map.size;
        thread->memory_handle = input.map.handle;
    } else if (input.op == 3) {
        thread->memory_handle = input.unmap.handle;
    }
}

static void memory_ioctl_exit(pid_t pid, struct traced_thread *thread, int64_t result) {
    unsigned char output[40];
    if (!thread->memory_pending) return;
    thread->memory_pending = false;
    if (result != 0 || read_remote(pid, thread->memory_argument, output, sizeof(output)) !=
                               (ssize_t)sizeof(output)) {
        return;
    }
    if (thread->memory_op == 0) {
        uint64_t handle;
        memcpy(&handle, output, sizeof(handle));
        record_memory(handle, 0, thread->memory_size, thread->memory_type);
        printf("memory alloc: handle=%" PRIu64 " size=%u type=%u\n",
               handle, thread->memory_size, thread->memory_type);
    } else if (thread->memory_op == 2) {
        struct mdw_mem_out_map mapped;
        memcpy(&mapped, output, sizeof(mapped));
        record_memory(thread->memory_handle, mapped.device_va, thread->memory_size, mapped.type);
        printf("memory map: handle=%" PRIu64 " size=%u type=%u dva=0x%" PRIx64 "\n",
               thread->memory_handle, thread->memory_size, mapped.type, mapped.device_va);
    }
}

static int capture_command(pid_t pid, uint64_t address) {
    unsigned char raw[96];
    struct mdw_cmd_in cmd;
    memset(&cmd, 0, sizeof(cmd));
    if (read_remote(pid, address, raw, sizeof(raw)) != (ssize_t)sizeof(raw)) {
        fprintf(stderr, "cannot read command argument at 0x%" PRIx64 ": %s\n",
                address, strerror(errno));
        return -1;
    }
    memcpy(&cmd, raw, sizeof(cmd));
    write_blob("/tmp/apusys-capture-command.bin", raw, sizeof(raw));
    printf("APUSYS command: op=%u uid=%" PRIu64 " subcmds=%u infos=0x%" PRIx64
           " adj=0x%" PRIx64 " fence=0x%" PRIx64 " exec=0x%" PRIx64 "\n",
           cmd.op, cmd.exec.uid, cmd.exec.num_subcmds, cmd.exec.subcmd_infos,
           cmd.exec.adj_matrix, cmd.exec.fence, cmd.exec.exec_infos);
    if (cmd.op != 0 || cmd.exec.num_subcmds == 0 || cmd.exec.num_subcmds > MAX_SUBCMDS) {
        fprintf(stderr, "invalid command header\n");
        return -1;
    }

    struct mdw_subcmd_info subcmds[MAX_SUBCMDS];
    size_t subcmd_bytes = cmd.exec.num_subcmds * sizeof(subcmds[0]);
    if (read_remote(pid, cmd.exec.subcmd_infos, subcmds, subcmd_bytes) != (ssize_t)subcmd_bytes) {
        fprintf(stderr, "cannot read subcommands: %s\n", strerror(errno));
        return -1;
    }
    write_blob("/tmp/apusys-capture-subcommands.bin", subcmds, subcmd_bytes);
    unsigned char adjacency[MAX_SUBCMDS * MAX_SUBCMDS];
    size_t adjacency_size = cmd.exec.num_subcmds * cmd.exec.num_subcmds;
    if (read_remote(pid, cmd.exec.adj_matrix, adjacency, adjacency_size) ==
        (ssize_t)adjacency_size) {
        write_blob("/tmp/apusys-capture-adjacency.bin", adjacency, adjacency_size);
        printf("adjacency:");
        for (size_t i = 0; i < adjacency_size; ++i) printf(" %02x", adjacency[i]);
        putchar('\n');
    }

    int dumps = 0;
    for (uint32_t i = 0; i < cmd.exec.num_subcmds; ++i) {
        printf("subcmd[%u]: type=%u boost=%u cmdbufs=%u descriptors=0x%" PRIx64 "\n",
               i, subcmds[i].type, subcmds[i].boost, subcmds[i].num_cmdbufs,
               subcmds[i].cmdbufs);
        if (subcmds[i].num_cmdbufs == 0 || subcmds[i].num_cmdbufs > MAX_CMDBUFS) continue;
        struct mdw_subcmd_cmdbuf buffers[MAX_CMDBUFS];
        size_t buffer_bytes = subcmds[i].num_cmdbufs * sizeof(buffers[0]);
        if (read_remote(pid, subcmds[i].cmdbufs, buffers, buffer_bytes) !=
            (ssize_t)buffer_bytes) {
            fprintf(stderr, "  cannot read command-buffer descriptors: %s\n", strerror(errno));
            continue;
        }
        char descriptor_path[128];
        snprintf(descriptor_path, sizeof(descriptor_path),
                 "/tmp/apusys-capture-descriptors-%u.bin", i);
        write_blob(descriptor_path, buffers, buffer_bytes);
        for (uint32_t j = 0; j < subcmds[i].num_cmdbufs; ++j) {
            printf("  cb[%u]: handle=%" PRIu64 " size=%u align=%u direction=%u\n",
                   j, buffers[j].handle, buffers[j].size, buffers[j].align,
                   buffers[j].direction);
            if (buffers[j].size != 0 && buffers[j].size <= (64U << 20) &&
                dump_fd(pid, buffers[j].handle, buffers[j].size, i, j) == 0) {
                ++dumps;
            }
        }
    }
    printf("captured memory map contains %zu buffers\n", memory_count);
    for (size_t i = 0; i < memory_count; ++i) {
        printf("memory[%zu]: handle=%" PRIu64 " size=%u type=%u dva=0x%" PRIx64 "\n",
               i, memories[i].handle, memories[i].size, memories[i].type,
               memories[i].device_va);
        if (memories[i].size != 0 && memories[i].size <= (64U << 20) &&
            dump_fd(pid, memories[i].handle, memories[i].size, 100, (unsigned)i) == 0) {
            ++dumps;
        }
    }
    return dumps;
}

static int attach_threads(pid_t pid) {
    char task_path[64];
    snprintf(task_path, sizeof(task_path), "/proc/%d/task", pid);
    DIR *directory = opendir(task_path);
    if (!directory) return -1;
    struct dirent *entry;
    while ((entry = readdir(directory)) != NULL) {
        char *end = NULL;
        long value = strtol(entry->d_name, &end, 10);
        if (*entry->d_name == '\0' || *end != '\0' || value <= 0) continue;
        pid_t tid = (pid_t)value;
        if (ptrace(PTRACE_SEIZE, tid, 0,
                   PTRACE_O_TRACESYSGOOD | PTRACE_O_TRACECLONE | PTRACE_O_TRACEEXIT) < 0) {
            fprintf(stderr, "cannot attach tid %d: %s\n", tid, strerror(errno));
            continue;
        }
        get_thread(tid, true);
        ptrace(PTRACE_INTERRUPT, tid, 0, 0);
    }
    closedir(directory);
    return thread_count == 0 ? -1 : 0;
}

static void detach_all(void) {
    for (size_t i = 0; i < thread_count; ++i) {
        ptrace(PTRACE_DETACH, threads[i].tid, 0, 0);
    }
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s PID\n", argv[0]);
        return 64;
    }
    pid_t pid = (pid_t)strtol(argv[1], NULL, 10);
    if (pid <= 0 || attach_threads(pid) < 0) {
        fprintf(stderr, "failed to attach to PID %d\n", pid);
        return 1;
    }
    printf("attached to %zu threads; waiting for APUSYS command ioctl\n", thread_count);

    for (size_t i = 0; i < thread_count; ++i) {
        int status;
        if (waitpid(threads[i].tid, &status, __WALL) > 0) {
            ptrace(PTRACE_SYSCALL, threads[i].tid, 0, 0);
        }
    }

    bool captured = false;
    while (!captured) {
        int status = 0;
        pid_t tid = waitpid(-1, &status, __WALL);
        if (tid < 0) {
            if (errno == EINTR) continue;
            break;
        }
        struct traced_thread *thread = get_thread(tid, true);
        if (!thread) break;
        if (WIFEXITED(status) || WIFSIGNALED(status)) continue;

        unsigned event = (unsigned)status >> 16;
        if (event == PTRACE_EVENT_CLONE) {
            unsigned long new_tid = 0;
            ptrace(PTRACE_GETEVENTMSG, tid, 0, &new_tid);
            get_thread((pid_t)new_tid, true);
            ptrace(PTRACE_SYSCALL, tid, 0, 0);
            continue;
        }

        int signal = WSTOPSIG(status);
        if (signal == (SIGTRAP | 0x80)) {
            if (thread->entering) {
                struct user_pt_regs_local regs;
                struct iovec regs_iov = {.iov_base = &regs, .iov_len = sizeof(regs)};
                if (ptrace(PTRACE_GETREGSET, tid, (void *)1, &regs_iov) == 0 &&
                    regs.regs[8] == SYS_ioctl) {
                    if (regs.regs[1] == APUSYS_MEM_IOCTL) {
                        memory_ioctl_enter(pid, thread, regs.regs[2]);
                    } else if (regs.regs[1] == APUSYS_CMD_IOCTL) {
                        printf("capturing tid=%d fd=%" PRIu64 " arg=0x%" PRIx64 "\n",
                               tid, regs.regs[0], regs.regs[2]);
                        int result = capture_command(pid, regs.regs[2]);
                        printf("capture complete: %d DMA buffers dumped\n", result);
                        captured = true;
                    }
                }
            } else if (thread->memory_pending) {
                struct user_pt_regs_local regs;
                struct iovec regs_iov = {.iov_base = &regs, .iov_len = sizeof(regs)};
                if (ptrace(PTRACE_GETREGSET, tid, (void *)1, &regs_iov) == 0) {
                    memory_ioctl_exit(pid, thread, (int64_t)regs.regs[0]);
                }
            }
            thread->entering = !thread->entering;
            ptrace(PTRACE_SYSCALL, tid, 0, 0);
        } else {
            ptrace(PTRACE_SYSCALL, tid, 0,
                   (void *)(intptr_t)(signal == SIGTRAP || signal == SIGSTOP ? 0 : signal));
        }
    }

    detach_all();
    return captured ? 0 : 2;
}
