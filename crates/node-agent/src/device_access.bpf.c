#define SEC(name) __attribute__((section(name), used))

typedef unsigned int u32;
typedef unsigned long long u64;

struct bpf_map_def {
    u32 type;
    u32 key_size;
    u32 value_size;
    u32 max_entries;
    u32 map_flags;
};

struct cgroup_device_ctx {
    u32 access_type;
    u32 major;
    u32 minor;
};

struct allowed_device_key {
    u64 cgroup_id;
    u32 major;
    u32 minor;
    u32 device_type;
    u32 reserved;
};

struct bpf_map_def SEC("maps") ALLOWED_DEVICES = {
    .type = 1,
    .key_size = sizeof(struct allowed_device_key),
    .value_size = sizeof(u32),
    .max_entries = 65536,
};

struct bpf_map_def SEC("maps") NVIDIA_DEVICE_MAJORS = {
    .type = 1,
    .key_size = sizeof(u32),
    .value_size = sizeof(u32),
    .max_entries = 64,
};

static void *(*map_lookup_elem)(void *map, const void *key) = (void *)1;
static u64 (*get_current_cgroup_id)(void) = (void *)80;

SEC("cgroup/dev")
int zerotgpu_device_access(struct cgroup_device_ctx *ctx) {
    u32 *protected_major = map_lookup_elem(&NVIDIA_DEVICE_MAJORS, &ctx->major);
    if (protected_major == 0) {
        return 1;
    }

    struct allowed_device_key key = {
        .cgroup_id = get_current_cgroup_id(),
        .major = ctx->major,
        .minor = ctx->minor,
        .device_type = ctx->access_type & 0xffff0000,
        .reserved = 0,
    };
    u32 *allowed_access = map_lookup_elem(&ALLOWED_DEVICES, &key);
    u32 requested_access = ctx->access_type & 0x0000ffff;
    return allowed_access != 0 && (*allowed_access & requested_access) == requested_access;
}

char LICENSE[] SEC("license") = "GPL";
