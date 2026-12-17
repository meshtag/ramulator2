/* aim_runtime.c: the trace runtime for CENT's GDDR6-AiM device, writing CENT's AiM commands.
 *
 * A device has 32 channels of 16 banks, a processing unit per bank, rows of 1024 values and
 * bursts of 16 (cent_simulation/utils.py defaults). An instance runs on the channel its x
 * program id picks, as the kernel's storage maps state (im_channels), and each lane on one bank.
 * By the tensor's role, a lane's streamed loads from one row are one MAC_ABK over the bursts
 * they touch, its operand loads write the channel's global buffer (WR_GB over the bursts of the
 * vector), each accumulator value it loads is a WR_BIAS and each it stores an RD_MAC. A
 * channel's 16 lanes must issue the same list, which the device runs as all-bank commands, and
 * channels whose lists agree share each command on one channel mask, channel 0 the mask's top
 * bit as CENT's hex_channel_mask writes it. Every value must sit where the compiler's storage map
 * puts it: a streamed tensor takes rows from a bump allocator, and its row and burst follow from
 * the slot. Moves between kernels and kernels whose lanes disagree are not modelled here.
 */
#define PIM_LAYOUT_TABLE_DEFINE
#include "im_runtime.h"
#include "pim_layout_table.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define AIM_CHANNELS 32
#define AIM_BANKS 16
#define AIM_ROW_VALUES 1024
#define AIM_BURST 16
#define MAX_TENSORS 16

enum { ROLE_STREAMED, ROLE_OPERAND, ROLE_ACCUMULATOR };

typedef struct {
  uint64_t base, bytes;
  int elem_size, n, role, row_base, rows;
} aim_tensor_t;

static aim_tensor_t tensors[MAX_TENSORS];
static int num_tensors, compute_phase, next_row;
static FILE *trace_fp;
static struct {
  uint64_t lane_mismatch, off_map, lane_off, overflow, instances, other_devices;
} stats;

/* ---- The compiler's storage maps, resolved as pim_runtime.c resolves them ---------------- */

typedef struct {
  int valid, n;
  int64_t base;
  int64_t stride[PIM_STORAGE_MAX_TERMS], extent[PIM_STORAGE_MAX_TERMS], mult[PIM_STORAGE_MAX_TERMS];
  int tile[PIM_STORAGE_MAX_TERMS], bits[PIM_STORAGE_MAX_TERMS], chbits[PIM_STORAGE_MAX_TERMS];
  int channels_log2; /* the channel bits the x program id's terms state, 0 without them */
  int chans_stated;  /* how many of them the terms hold, the rest a copy in each channel */
  int device_axes;   /* the program id axes (bit 1 y, bit 2 z) its terms state as the device */
  int64_t devices;   /* the devices those terms spread it over */
  const int32_t *img;
} storage_map_t;
static storage_map_t storage[MAX_TENSORS];
static int64_t launch_args[32];
static int launch_nargs = -1, launch_grid[3], channel_bits, device_axes;

static int sym(const int32_t *w, int64_t *out) {
  int64_t v = w[0];
  for (int i = 1; i <= 3; i++) {
    if (w[i] < 0)
      continue;
    if (w[i] >= launch_nargs)
      return 0;
    v *= launch_args[w[i]];
  }
  *out = v;
  return 1;
}

static int log2_exact(int64_t v) {
  int k = 0;
  while ((int64_t)1 << k < v)
    k++;
  return k;
}

static int resolve(const int32_t *rec, storage_map_t *out) {
  int n = rec[PIM_SW_NUM_TERMS];
  if (n < 0 || n > PIM_STORAGE_MAX_TERMS)
    return 0;
  storage_map_t m = {0};
  m.devices = 1;
  int64_t mult = (int64_t)1 << rec[PIM_SW_REG_BITS];
  int ok = 1, tiles = 0;
  for (int j = 0; j < n && ok; j++) {
    const int32_t *t = rec + PIM_STORAGE_HEAD_WORDS + j * PIM_STORAGE_TERM_WORDS;
    ok = sym(t + PIM_ST_STRIDE, &m.stride[j]) && m.stride[j] > 0;
    m.tile[j] = -1;
    if (t[PIM_ST_KIND] == 0) {
      m.extent[j] = t[PIM_ST_EXTENT];
      m.bits[j] = log2_exact(t[PIM_ST_EXTENT]);
      m.tile[j] = tiles++;
      continue;
    }
    if (t[PIM_ST_KIND] == 1) {
      int64_t ub, lb = t[PIM_ST_LB], step = t[PIM_ST_STEP];
      ok = ok && sym(t + PIM_ST_UB, &ub) && step > 0;
      m.extent[j] = ok && ub > lb ? (ub - lb + step - 1) / step : 0;
    } else {
      int axis = t[PIM_ST_DIM];
      m.extent[j] = axis >= 0 && axis < 3 ? pim_pid_digit_extent(launch_grid[axis], t) : 0;
      m.chbits[j] = pim_pid_digit_channel_bits(t);
      if (axis == 0) {
        m.chans_stated += m.chbits[j];
        if (t[PIM_ST_CHANNEL_BITS])
          m.channels_log2 = t[PIM_ST_CHANNEL_BITS];
      } else if (m.chbits[j]) { /* a device axis: its coordinate picks the device, no slot */
        m.device_axes |= 1 << axis;
        m.devices *= m.extent[j] > 0 ? m.extent[j] : 1;
      }
    }
    m.mult[j] = mult;
    int64_t per = m.extent[j] > 0 ? m.extent[j] : 1;
    mult *= (per + ((int64_t)1 << m.chbits[j]) - 1) >> m.chbits[j];
  }
  /* Largest stride first. Of equal strides the wider term first, since a term of extent 1 is
   * always 0 and must not take the other's coordinate. */
  for (int a = 1; a < n; a++)
    for (int b = a; b > 0 && (m.stride[b] > m.stride[b - 1] ||
                              (m.stride[b] == m.stride[b - 1] && m.extent[b] > m.extent[b - 1]));
         b--) {
#define SWAP(f) do { __typeof__(m.f[0]) x = m.f[b]; m.f[b] = m.f[b - 1]; m.f[b - 1] = x; } while (0)
      SWAP(stride); SWAP(extent); SWAP(mult); SWAP(tile); SWAP(bits); SWAP(chbits);
#undef SWAP
    }
  for (int a = 0; a < n && ok; a++) {
    int64_t reach = 0;
    for (int b = a + 1; b < n; b++)
      reach += (m.extent[b] > 0 ? m.extent[b] - 1 : 0) * m.stride[b];
    ok = m.stride[a] > reach;
  }
  if (!ok)
    return 0;
  m.valid = 1;
  m.n = n;
  m.base = rec[PIM_SW_BASE];
  m.img = rec + PIM_STORAGE_HEAD_WORDS + PIM_STORAGE_MAX_TERMS * PIM_STORAGE_TERM_WORDS;
  *out = m;
  return 1;
}

static int map_slot(const storage_map_t *m, int64_t elem, int *lane, int64_t *slot) {
  int64_t e = elem - m->base, reg = 0, it = 0;
  int ln = 0;
  if (e < 0)
    return 0;
  for (int j = 0; j < m->n; j++) {
    int64_t c = e / m->stride[j];
    if (m->extent[j] > 0 && c >= m->extent[j])
      return 0;
    e -= c * m->stride[j];
    if (m->tile[j] < 0) {
      it += (c >> m->chbits[j]) * m->mult[j];
      continue;
    }
    const int32_t *img = m->img + m->tile[j] * PIM_STORAGE_MAX_BITS * 2;
    for (int b = 0; b < m->bits[j]; b++)
      if (c >> b & 1) {
        ln ^= img[2 * b];
        reg ^= img[2 * b + 1];
      }
  }
  if (e)
    return 0;
  *lane = ln;
  *slot = reg + it;
  return 1;
}

/* Whether a map places values on lanes, rather than a copy in each. */
static int map_states_lanes(const storage_map_t *m) {
  for (int j = 0; j < m->n; j++)
    if (m->tile[j] >= 0)
      for (int b = 0; b < m->bits[j]; b++)
        if (m->img[m->tile[j] * PIM_STORAGE_MAX_BITS * 2 + 2 * b])
          return 1;
  return 0;
}

/* The launch the harness replays. Resolves the maps, takes the channel bits and gives each
 * streamed tensor rows enough for its share of a bank. */
void pim_set_launch(const int64_t *args, int nargs, int gx, int gy, int gz) {
  launch_nargs = nargs < 32 ? nargs : 32;
  for (int i = 0; i < launch_nargs; i++)
    launch_args[i] = args[i];
  launch_grid[0] = gx;
  launch_grid[1] = gy;
  launch_grid[2] = gz;
  memset(storage, 0, sizeof storage);
  channel_bits = device_axes = 0;
  if ((int)__pim_storage_rec_words != PIM_STORAGE_REC_WORDS) {
    fprintf(stderr, "[aim-runtime] ERROR: the kernel states no storage maps of this runtime's "
                    "width (%d words), compile it with im_storage_layout\n",
            (int)__pim_storage_rec_words);
    exit(1);
  }
  for (int r = 0; r < (int)__pim_storage_count; r++) {
    const int32_t *rec = __pim_storage_table + (size_t)r * PIM_STORAGE_REC_WORDS;
    int tid = rec[PIM_SW_ARG];
    if (tid < 0 || tid >= MAX_TENSORS || !resolve(rec, &storage[tid]))
      continue;
    if (storage[tid].channels_log2)
      channel_bits = storage[tid].channels_log2;
    device_axes |= storage[tid].device_axes;
  }
  if ((1 << channel_bits) > AIM_CHANNELS) {
    fprintf(stderr, "[aim-runtime] ERROR: %d channels, the device has %d\n", 1 << channel_bits,
            AIM_CHANNELS);
    exit(1);
  }
  next_row = 0;
  for (int i = 0; i < num_tensors; i++) {
    aim_tensor_t *t = &tensors[i];
    if (t->role != ROLE_STREAMED || !storage[i].valid)
      continue;
    int64_t units = (map_states_lanes(&storage[i]) ? AIM_BANKS : 1) *
                    ((int64_t)1 << storage[i].chans_stated) * storage[i].devices;
    int64_t share = (t->n + units - 1) / units;
    t->row_base = next_row;
    t->rows = (int)((share + AIM_ROW_VALUES - 1) / AIM_ROW_VALUES);
    next_row += t->rows;
  }
}

/* ---- Commands ----------------------------------------------------------------------------- */

typedef struct {
  char op; /* G WR_GB, B WR_BIAS, M MAC_ABK, R RD_MAC */
  int size, row;
  int64_t last_burst;
} aim_cmd_t;
typedef struct {
  aim_cmd_t *v;
  size_t n, cap;
} cmd_list_t;
static cmd_list_t lane_list[AIM_BANKS], chan_list[AIM_CHANNELS];
static int cur_pid = -1;

/* Host writes into the banks, as CENT's W MEM lines: one per burst a store touches, at the bank
 * that holds the value, in the order the instances issue them. They reach single banks, so they
 * stay apart from the all-bank commands and are written before them. */
typedef struct {
  int ch, bank, row;
  int64_t burst;
} host_w_t;
static host_w_t *host_w;
static size_t host_n, host_cap;

static void push(cmd_list_t *l, char op, int size, int row, int64_t burst) {
  if (l->n == l->cap) {
    l->cap = l->cap ? 2 * l->cap : 256;
    l->v = (aim_cmd_t *)realloc(l->v, l->cap * sizeof *l->v);
    if (!l->v) {
      fprintf(stderr, "[aim-runtime] ERROR: no memory for commands\n");
      exit(1);
    }
  }
  l->v[l->n++] = (aim_cmd_t){op, size, row, burst};
}

static int same(const aim_cmd_t *a, const aim_cmd_t *b) {
  return a->op == b->op && a->size == b->size && a->row == b->row;
}

static int same_list(const cmd_list_t *a, const cmd_list_t *b) {
  if (a->n != b->n)
    return 0;
  for (size_t i = 0; i < a->n; i++)
    if (!same(&a->v[i], &b->v[i]))
      return 0;
  return 1;
}

/* The instance's lanes must agree, and lane 0's list joins its channel's. */
static void close_instance(void) {
  if (cur_pid < 0)
    return;
  stats.instances++;
  for (int l = 1; l < AIM_BANKS; l++)
    if (lane_list[l].n && !same_list(&lane_list[0], &lane_list[l])) {
      stats.lane_mismatch++;
      break;
    }
  cmd_list_t *c = &chan_list[cur_pid & ((1 << channel_bits) - 1)];
  for (size_t i = 0; i < lane_list[0].n; i++) {
    const aim_cmd_t *x = &lane_list[0].v[i];
    push(c, x->op, x->size, x->row, x->last_burst);
  }
  for (int l = 0; l < AIM_BANKS; l++)
    lane_list[l].n = 0;
}

static int find_tensor(uint64_t addr) {
  for (int i = 0; i < num_tensors; i++)
    if (addr >= tensors[i].base && addr < tensors[i].base + tensors[i].bytes)
      return i;
  return -1;
}

static void trace_access_range(uint64_t addr, uint64_t size, int is_write) {
  if (!compute_phase)
    return;
  /* Where the storage maps state program id y or z as the device, the trace is device 0's, the
   * share a device-level plan prices. */
  if ((device_axes & 2 && __pim_get_program_id_y() != 0) ||
      (device_axes & 4 && __pim_get_program_id_z() != 0)) {
    stats.other_devices++;
    return;
  }
  int pid = __pim_get_program_id(), lane = __pim_get_bank_id();
  if (pid != cur_pid) {
    close_instance();
    cur_pid = pid;
  }
  if (lane < 0 || lane >= AIM_BANKS)
    return;
  int ti = find_tensor(addr);
  if (ti < 0)
    return;
  aim_tensor_t *t = &tensors[ti];
  cmd_list_t *L = &lane_list[lane];
  uint64_t n = size / (uint64_t)t->elem_size;
  for (uint64_t i = 0; i < (n ? n : 1); i++) {
    int64_t e = (int64_t)((addr - t->base) / (uint64_t)t->elem_size + i);
    aim_cmd_t *last = L->n ? &L->v[L->n - 1] : NULL;
    if (t->role == ROLE_ACCUMULATOR) {
      push(L, is_write ? 'R' : 'B', 0, 0, -1);
      continue;
    }
    if (is_write && t->role == ROLE_STREAMED) {
      int ulane;
      int64_t slot;
      if (!storage[ti].valid || !map_slot(&storage[ti], e, &ulane, &slot)) {
        stats.off_map++;
        continue;
      }
      if (map_states_lanes(&storage[ti]) && ulane != lane)
        stats.lane_off++;
      int ch = cur_pid & ((1 << channel_bits) - 1);
      int row = t->row_base + (int)(slot / AIM_ROW_VALUES);
      int64_t burst = (slot % AIM_ROW_VALUES) / AIM_BURST;
      if (host_n && host_w[host_n - 1].ch == ch && host_w[host_n - 1].bank == lane &&
          host_w[host_n - 1].row == row && host_w[host_n - 1].burst == burst)
        continue;
      if (host_n == host_cap) {
        host_cap = host_cap ? 2 * host_cap : 1024;
        host_w = (host_w_t *)realloc(host_w, host_cap * sizeof *host_w);
        if (!host_w) {
          fprintf(stderr, "[aim-runtime] ERROR: no memory for host writes\n");
          exit(1);
        }
      }
      host_w[host_n++] = (host_w_t){ch, lane, row, burst};
      continue;
    }
    if (is_write)
      continue;
    if (t->role == ROLE_OPERAND) {
      int64_t burst = e / AIM_BURST;
      if (last && last->op == 'G') {
        if (burst != last->last_burst) {
          last->size++;
          last->last_burst = burst;
        }
      } else {
        push(L, 'G', 1, 0, burst);
      }
      continue;
    }
    int ulane;
    int64_t slot;
    if (!storage[ti].valid || !map_slot(&storage[ti], e, &ulane, &slot)) {
      stats.off_map++;
      continue;
    }
    if (map_states_lanes(&storage[ti]) && ulane != lane)
      stats.lane_off++;
    int row = t->row_base + (int)(slot / AIM_ROW_VALUES);
    int64_t burst = (slot % AIM_ROW_VALUES) / AIM_BURST;
    if (slot / AIM_ROW_VALUES >= t->rows)
      stats.overflow++;
    if (last && last->op == 'M' && last->row == row) {
      if (burst != last->last_burst) {
        last->size++;
        last->last_burst = burst;
      }
    } else {
      push(L, 'M', 1, row, burst);
    }
  }
}

void __mem_trace_load(void *addr, uint64_t size, uint64_t lanes) {
  (void)lanes;
  if (trace_fp)
    trace_access_range((uint64_t)addr, size, 0);
}

void __mem_trace_store(void *addr, uint64_t size, uint64_t lanes) {
  (void)lanes;
  if (trace_fp)
    trace_access_range((uint64_t)addr, size, 1);
}

/* ---- Public API --------------------------------------------------------------------------- */

void aim_init(const char *trace_file) {
  if (trace_fp)
    fclose(trace_fp);
  trace_fp = fopen(trace_file ? trace_file : "aim_trace.txt", "w");
  if (!trace_fp) {
    fprintf(stderr, "[aim-runtime] ERROR: cannot open %s\n", trace_file);
    exit(1);
  }
  memset(&stats, 0, sizeof stats);
  num_tensors = compute_phase = next_row = channel_bits = device_axes = 0;
  host_n = 0;
  cur_pid = -1;
  launch_nargs = -1;
  for (int c = 0; c < AIM_CHANNELS; c++)
    chan_list[c].n = 0;
  for (int l = 0; l < AIM_BANKS; l++)
    lane_list[l].n = 0;
}

int aim_register_tensor(void *ptr, const int *dims, int ndims, int elem_size, int role) {
  if (num_tensors >= MAX_TENSORS)
    return -1;
  int n = 1;
  for (int i = 0; i < ndims; i++)
    n *= dims[i];
  tensors[num_tensors] = (aim_tensor_t){(uint64_t)ptr, (uint64_t)n * (uint64_t)elem_size,
                                        elem_size, n, role, 0, 0};
  return num_tensors++;
}

void aim_set_phase(int phase) { compute_phase = phase == 1; }

void aim_finalize(void) {
  if (!trace_fp)
    return;
  close_instance();
  cur_pid = -1;
  for (size_t i = 0; i < host_n; i++)
    fprintf(trace_fp, "W MEM %d %d %d\n", host_w[i].ch, host_w[i].bank, host_w[i].row);
  /* Channels whose lists agree share each command on one mask. */
  int done[AIM_CHANNELS] = {0}, groups = 0;
  uint64_t commands = 0;
  for (int c = 0; c < AIM_CHANNELS; c++) {
    if (done[c] || !chan_list[c].n)
      continue;
    unsigned long long mask = 0;
    for (int d = c; d < AIM_CHANNELS; d++)
      if (!done[d] && chan_list[d].n && same_list(&chan_list[c], &chan_list[d])) {
        done[d] = 1;
        mask |= 1ULL << (AIM_CHANNELS - 1 - d);
      }
    groups++;
    for (size_t i = 0; i < chan_list[c].n; i++) {
      const aim_cmd_t *x = &chan_list[c].v[i];
      commands++;
      if (x->op == 'G')
        fprintf(trace_fp, "AiM WR_GB %d 0 0x%llx\n", x->size, mask);
      else if (x->op == 'B')
        fprintf(trace_fp, "AiM WR_BIAS 0 0x%llx\n", mask);
      else if (x->op == 'M')
        fprintf(trace_fp, "AiM MAC_ABK %d 0x%llx %d\n", x->size, mask, x->row);
      else
        fprintf(trace_fp, "AiM RD_MAC 0 0x%llx\n", mask);
    }
  }
  fprintf(trace_fp, "AiM EOC\n");
  fclose(trace_fp);
  trace_fp = NULL;
  fprintf(stderr, "[aim-runtime] AiM: commands %" PRIu64 ", host writes %zu, channel groups %d, "
                  "instances %" PRIu64 ", lanes disagree %" PRIu64 ", off map %" PRIu64
                  ", lane off %" PRIu64 ", overflow %" PRIu64 ", other devices' accesses %" PRIu64
                  "\n",
          commands, host_n, groups, stats.instances, stats.lane_mismatch, stats.off_map,
          stats.lane_off, stats.overflow, stats.other_devices);
}
