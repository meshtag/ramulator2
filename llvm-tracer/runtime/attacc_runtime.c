/* attacc_runtime.c: the trace runtime for AttAcc's bank-level device (AttAcc_bank in
 * scale-snu/attacc_simulator), writing the PIM commands its Ramulator2 frontend reads
 * (pim_ramulator_src/pim_loadstore_trace.cpp) at the addresses its HBM3-PIM mapper splits.
 *
 * One HBM3 stack as AttAcc simulates it (HBM3_8Gb_2R, 16 channels): a channel has 2
 * pseudo-channels, 2 ranks and 4 bank groups of 4 banks, a processing unit per bank, and rows of
 * 32 columns of 16 values. AttAcc's generators address pseudo-channel 0 for both pseudo-channels,
 * which run in lockstep, and so does this runtime. An instance runs on the channel its x program
 * id picks (im_channels). A lane is 4 banks: the kernel states which bank-address fields its index
 * takes (im_lane_banks, fields numbered 0 pseudo-channel, 1 rank, 2 bank group, 3 bank), and the
 * fields left out are the lane's own banks, which bits 4 and 5 of a slot name (bits 0-3 the value
 * in a burst, the bits above the column, then the row). By the tensor's role:
 *  - a streamed load is a MAC_AB: every lane of the channel reads the same column of one row in
 *    each of its banks;
 *  - an operand load writes the GEMV buffers, WR_GB from the host or MV_GB from the softmax buffer
 *    for a buffered tensor, one command a burst for the banks whose contents agree, its address
 *    naming the fields the contents differ on. A value already in the buffer is read from it;
 *  - a store moves a burst of the lane's results to the softmax buffer (MV_SB), the lane's own
 *    banks summed on the way, as AttAcc's commands leave their fields at 0.
 * The kernel's barriers (im_barriers) are a PIM_BARRIER on every channel. Between two all-bank
 * commands of an instance the lanes' buffer writes and moves go lane by lane, and between two
 * barriers the channels take turns command by command, as AttAcc's generators order them.
 */
#define PIM_LAYOUT_TABLE_DEFINE
#include "im_runtime.h"
#include "pim_layout_table.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define AT_CHANNELS 16
#define AT_LANES 16
#define AT_LANE_BANKS 4
#define AT_BURST 16
#define AT_COLS 32
#define AT_ROWS (1 << 14)
#define AT_LANE_COLUMN (AT_LANE_BANKS * AT_BURST) /* a lane's values in one column */
#define AT_LANE_ROW (AT_COLS * AT_LANE_COLUMN)     /* and in one row */
#define MAX_TENSORS 16

/* The fields of a bank's address, as HBM3-PIM's mapper splits a byte address
 * (CH pCH Ra BG Ba Ro Co, 32-byte columns): bits and position. */
enum { F_PCH, F_RANK, F_BG, F_BANK, F_FIELDS };
static const int field_width[F_FIELDS] = {1, 1, 2, 2};
static const int field_shift[F_FIELDS] = {29, 28, 26, 24};
#define SHIFT_COL 5
#define SHIFT_ROW 10
#define SHIFT_CH 30

__attribute__((weak)) extern const int32_t __pim_lane_banks[F_FIELDS];
__attribute__((weak)) extern const int32_t __pim_lane_banks_count;
const int32_t __pim_lane_banks[F_FIELDS] = {0};
const int32_t __pim_lane_banks_count = 0;

enum { ROLE_STREAMED, ROLE_OPERAND, ROLE_ACCUMULATOR, ROLE_BUFFERED };

typedef struct {
  uint64_t base, bytes;
  int elem_size, n, role, row_base, rows;
  uint32_t *resident; /* the instance whose buffer holds each element, + 1 */
} at_tensor_t;

static at_tensor_t tensors[MAX_TENSORS];
static int num_tensors, compute_phase, next_row;
static FILE *trace_fp;
static struct {
  uint64_t lane_mismatch, off_map, lane_off, overflow, instances, other_devices, buffer_reads,
      accumulator_loads, other_writes, barriers;
} stats;

static void fail(const char *msg) {
  fprintf(stderr, "[attacc-runtime] ERROR: %s\n", msg);
  exit(1);
}

/* ---- The compiler's storage maps, resolved as aim_runtime.c resolves them ----------------- */

typedef struct {
  int valid, n;
  int64_t base, slots;
  int64_t stride[PIM_STORAGE_MAX_TERMS], extent[PIM_STORAGE_MAX_TERMS], mult[PIM_STORAGE_MAX_TERMS];
  int tile[PIM_STORAGE_MAX_TERMS], bits[PIM_STORAGE_MAX_TERMS], chbits[PIM_STORAGE_MAX_TERMS];
  int channels_log2, chans_stated, device_axes, lanes_used;
  int64_t devices;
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
      } else if (m.chbits[j]) {
        m.device_axes |= 1 << axis;
        m.devices *= m.extent[j] > 0 ? m.extent[j] : 1;
      }
    }
    m.mult[j] = mult;
    int64_t per = m.extent[j] > 0 ? m.extent[j] : 1;
    mult *= (per + ((int64_t)1 << m.chbits[j]) - 1) >> m.chbits[j];
  }
  m.slots = mult;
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
  /* The lane bits the map's lanes vary in: a copy in every lane uses none. */
  for (int j = 0; j < n; j++)
    if (m.tile[j] >= 0)
      for (int b = 0; b < m.bits[j]; b++)
        m.lanes_used |= m.img[m.tile[j] * PIM_STORAGE_MAX_BITS * 2 + 2 * b];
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

/* ---- Lanes and banks ---------------------------------------------------------------------- */

static int lane_field[4], lane_fbit[4]; /* lane index bit -> field and its bit */
static int own_field[2], own_fbit[2];   /* a lane's own bank bit -> field and its bit */

static void set_lane_banks(void) {
  int used[F_FIELDS] = {0}, at = 0, own = 0;
  if (__pim_lane_banks_count <= 0)
    fail("the kernel states no lane banks, compile it with im_lane_banks");
  for (int i = 0; i < __pim_lane_banks_count; i++) {
    int f = __pim_lane_banks[i];
    if (f < 0 || f >= F_FIELDS || used[f])
      fail("im_lane_banks names a field this device lacks, or one twice");
    used[f] = 1;
    for (int b = 0; b < field_width[f]; b++) {
      if (at == 4)
        fail("im_lane_banks gives a lane more than 4 bits, a channel has 16 lanes");
      lane_field[at] = f;
      lane_fbit[at++] = b;
    }
  }
  if (at != 4)
    fail("im_lane_banks gives a lane fewer than 4 bits, a channel has 16 lanes");
  for (int f = 0; f < F_FIELDS; f++)
    for (int b = 0; !used[f] && b < field_width[f]; b++) {
      own_field[own] = f;
      own_fbit[own++] = b;
    }
}

/* The fields of lane `lane`'s own bank `own`, the lane bits outside `lane_mask` left at 0. */
static void bank_fields(int lane, int lane_mask, int own, int *fv) {
  memset(fv, 0, F_FIELDS * sizeof *fv);
  for (int i = 0; i < 4; i++)
    if ((lane & lane_mask) >> i & 1)
      fv[lane_field[i]] |= 1 << lane_fbit[i];
  for (int j = 0; j < 2; j++)
    if (own >> j & 1)
      fv[own_field[j]] |= 1 << own_fbit[j];
}

static uint64_t address(int ch, const int *fv, int row, int col) {
  uint64_t a = (uint64_t)ch << SHIFT_CH;
  for (int f = 0; f < F_FIELDS; f++)
    a |= (uint64_t)fv[f] << field_shift[f];
  return a | (uint64_t)row << SHIFT_ROW | (uint64_t)col << SHIFT_COL;
}

/* The launch the harness replays: resolves the maps, takes the channel bits and the lanes, and
 * gives each streamed tensor rows enough for a lane's share. */
void pim_set_launch(const int64_t *args, int nargs, int gx, int gy, int gz) {
  launch_nargs = nargs < 32 ? nargs : 32;
  for (int i = 0; i < launch_nargs; i++)
    launch_args[i] = args[i];
  launch_grid[0] = gx;
  launch_grid[1] = gy;
  launch_grid[2] = gz;
  memset(storage, 0, sizeof storage);
  channel_bits = device_axes = 0;
  if ((int)__pim_storage_rec_words != PIM_STORAGE_REC_WORDS)
    fail("the kernel states no storage maps of this runtime's width, compile it with "
         "im_storage_layout");
  set_lane_banks();
  for (int r = 0; r < (int)__pim_storage_count; r++) {
    const int32_t *rec = __pim_storage_table + (size_t)r * PIM_STORAGE_REC_WORDS;
    int tid = rec[PIM_SW_ARG];
    if (tid < 0 || tid >= MAX_TENSORS || !resolve(rec, &storage[tid]))
      continue;
    if (storage[tid].channels_log2)
      channel_bits = storage[tid].channels_log2;
    device_axes |= storage[tid].device_axes;
  }
  if ((1 << channel_bits) > AT_CHANNELS)
    fail("the kernel spreads over more channels than an HBM3 stack has");
  next_row = 0;
  for (int i = 0; i < num_tensors; i++) {
    at_tensor_t *t = &tensors[i];
    if (t->role != ROLE_STREAMED || !storage[i].valid)
      continue;
    t->row_base = next_row;
    t->rows = (int)((storage[i].slots + AT_LANE_ROW - 1) / AT_LANE_ROW);
    next_row += t->rows;
  }
}

/* ---- Commands ----------------------------------------------------------------------------- */

typedef struct {
  char op; /* M MAC_AB, G WR_GB, V MV_GB, S MV_SB, B barrier */
  int fv[F_FIELDS];
  int row, col, count;
} at_cmd_t;
typedef struct {
  at_cmd_t *v;
  size_t n, cap;
} cmd_list_t;
static cmd_list_t lane_list[AT_LANES], chan_list[AT_CHANNELS], block;
static int cur_pid = -1, streams;
static uint32_t instance_id;

static at_cmd_t *push(cmd_list_t *l, at_cmd_t c) {
  if (l->n == l->cap) {
    l->cap = l->cap ? 2 * l->cap : 256;
    l->v = (at_cmd_t *)realloc(l->v, l->cap * sizeof *l->v);
    if (!l->v)
      fail("no memory for commands");
  }
  l->v[l->n] = c;
  return &l->v[l->n++];
}

static int is_all_bank(char op) { return op == 'M' || op == 'B'; }

static int same_cmd(const at_cmd_t *a, const at_cmd_t *b) {
  return a->op == b->op && a->row == b->row && a->col == b->col &&
         !memcmp(a->fv, b->fv, sizeof a->fv);
}

static int addr_order(const void *pa, const void *pb) {
  const at_cmd_t *a = (const at_cmd_t *)pa, *b = (const at_cmd_t *)pb;
  uint64_t x = address(0, a->fv, 0, 0), y = address(0, b->fv, 0, 0);
  if (x != y)
    return x < y ? -1 : 1;
  return (a->col > b->col) - (a->col < b->col);
}

/* The lanes' lists become the channel's: the all-bank commands must agree and go once, and the
 * buffer writes and moves between them go lane by lane, a lane's buffer writes in address order,
 * each command once. A move's count tells two moves of one lane apart. */
static void close_instance(void) {
  if (cur_pid < 0)
    return;
  stats.instances++;
  size_t at[AT_LANES] = {0};
  int ch = cur_pid & ((1 << channel_bits) - 1);
  push(&chan_list[ch], (at_cmd_t){'I', {0}, cur_pid, 0, 0}); /* where the instance starts */
  for (;;) {
    block.n = 0;
    for (int l = 0; l < AT_LANES; l++) {
      size_t start = block.n, moves = 0;
      for (; at[l] < lane_list[l].n && !is_all_bank(lane_list[l].v[at[l]].op); at[l]++) {
        at_cmd_t c = lane_list[l].v[at[l]];
        if (c.op == 'S')
          c.count = (int)moves++;
        push(&block, c);
      }
      size_t writes = start;
      while (writes < block.n && block.v[writes].op != 'S')
        writes++;
      qsort(block.v + start, writes - start, sizeof *block.v, addr_order);
      for (size_t i = start; i < block.n; i++) {
        int dup = 0;
        for (size_t j = 0; j < start && !dup; j++)
          dup = same_cmd(&block.v[i], &block.v[j]) && block.v[i].count == block.v[j].count;
        if (dup) {
          memmove(block.v + i, block.v + i + 1, (block.n - i - 1) * sizeof *block.v);
          block.n--;
          i--;
        }
      }
    }
    for (size_t i = 0; i < block.n; i++)
      push(&chan_list[ch], block.v[i]);
    const at_cmd_t *sep = at[0] < lane_list[0].n ? &lane_list[0].v[at[0]] : NULL;
    int more = 0;
    for (int l = 0; l < AT_LANES; l++) {
      const at_cmd_t *x = at[l] < lane_list[l].n ? &lane_list[l].v[at[l]] : NULL;
      if ((x == NULL) != (sep == NULL) || (x && !same_cmd(x, sep))) {
        stats.lane_mismatch++;
        break;
      }
      more |= x != NULL;
    }
    if (!more)
      break;
    push(&chan_list[ch], *sep);
    for (int l = 0; l < AT_LANES; l++)
      if (at[l] < lane_list[l].n)
        at[l]++;
  }
  for (int l = 0; l < AT_LANES; l++)
    lane_list[l].n = 0;
}

static int find_tensor(uint64_t addr) {
  for (int i = 0; i < num_tensors; i++)
    if (addr >= tensors[i].base && addr < tensors[i].base + tensors[i].bytes)
      return i;
  return -1;
}

/* The executing lane's list, NULL outside the compute phase, on another device or off the lanes. */
static cmd_list_t *current_lane(int *lane) {
  if (!compute_phase)
    return NULL;
  if ((device_axes & 2 && __pim_get_program_id_y() != 0) ||
      (device_axes & 4 && __pim_get_program_id_z() != 0)) {
    stats.other_devices++;
    return NULL;
  }
  int pid = __pim_get_program_id();
  *lane = __pim_get_bank_id();
  if (pid != cur_pid) {
    close_instance();
    cur_pid = pid;
    instance_id++;
  }
  return *lane >= 0 && *lane < AT_LANES ? &lane_list[*lane] : NULL;
}

static void trace_access_range(uint64_t addr, uint64_t size, int is_write) {
  int lane;
  cmd_list_t *L = current_lane(&lane);
  int ti = L ? find_tensor(addr) : -1;
  if (ti < 0)
    return;
  at_tensor_t *t = &tensors[ti];
  storage_map_t *m = &storage[ti];
  uint64_t n = size / (uint64_t)t->elem_size;
  for (uint64_t i = 0; i < (n ? n : 1); i++) {
    int64_t e = (int64_t)((addr - t->base) / (uint64_t)t->elem_size + i);
    at_cmd_t *last = L->n ? &L->v[L->n - 1] : NULL;
    if (t->role == ROLE_ACCUMULATOR) {
      if (!is_write) {
        stats.accumulator_loads++;
        continue;
      }
      if (last && last->op == 'S' && last->row == ti && last->count < AT_BURST) {
        last->count++;
        continue;
      }
      at_cmd_t c = {'S', {0}, ti, 0, 1}; /* row holds the tensor while the burst fills */
      bank_fields(lane, 0xf, 0, c.fv);    /* own banks summed on the way */
      c.fv[F_PCH] = 0;                    /* pseudo-channels in lockstep */
      push(L, c);
      continue;
    }
    if (is_write) {
      stats.other_writes++;
      continue;
    }
    int ulane;
    int64_t slot;
    if (t->role == ROLE_OPERAND || t->role == ROLE_BUFFERED) {
      if (t->resident[e] == instance_id) {
        stats.buffer_reads++;
        continue;
      }
      if (!m->valid || !map_slot(m, e, &ulane, &slot)) {
        stats.off_map++;
        continue;
      }
      t->resident[e] = instance_id;
      at_cmd_t c = {t->role == ROLE_OPERAND ? 'G' : 'V', {0}, 0, (int)(slot / AT_LANE_COLUMN), 0};
      bank_fields(lane, m->lanes_used, (int)(slot / AT_BURST % AT_LANE_BANKS), c.fv);
      c.fv[F_PCH] = 0;
      if (last && same_cmd(last, &c))
        continue;
      push(L, c);
      continue;
    }
    if (!m->valid || !map_slot(m, e, &ulane, &slot)) {
      stats.off_map++;
      continue;
    }
    if (m->lanes_used && ulane != lane)
      stats.lane_off++;
    if (slot / AT_LANE_ROW >= t->rows || t->row_base + slot / AT_LANE_ROW >= AT_ROWS)
      stats.overflow++;
    at_cmd_t c = {'M', {0}, t->row_base + (int)(slot / AT_LANE_ROW),
                  (int)(slot / AT_LANE_COLUMN % AT_COLS), 0};
    if (last && same_cmd(last, &c))
      continue;
    push(L, c);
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

/* A barrier the kernel wrote (im_barriers). */
void __pim_barrier(void) {
  int lane;
  cmd_list_t *L = trace_fp ? current_lane(&lane) : NULL;
  if (L)
    push(L, (at_cmd_t){'B', {0}, 0, 0, 0});
}

/* ---- Public API --------------------------------------------------------------------------- */

void attacc_init(const char *trace_file) {
  if (trace_fp)
    fclose(trace_fp);
  trace_fp = fopen(trace_file ? trace_file : "attacc_trace.txt", "w");
  if (!trace_fp) {
    fprintf(stderr, "[attacc-runtime] ERROR: cannot open %s\n", trace_file);
    exit(1);
  }
  memset(&stats, 0, sizeof stats);
  for (int i = 0; i < num_tensors; i++)
    free(tensors[i].resident);
  num_tensors = compute_phase = next_row = channel_bits = device_axes = 0;
  cur_pid = -1;
  launch_nargs = -1;
  for (int c = 0; c < AT_CHANNELS; c++)
    chan_list[c].n = 0;
  for (int l = 0; l < AT_LANES; l++)
    lane_list[l].n = 0;
}

int attacc_register_tensor(void *ptr, const int *dims, int ndims, int elem_size, int role) {
  if (num_tensors >= MAX_TENSORS)
    return -1;
  int n = 1;
  for (int i = 0; i < ndims; i++)
    n *= dims[i];
  uint32_t *resident = (uint32_t *)calloc((size_t)(n ? n : 1), sizeof *resident);
  if (!resident)
    fail("no memory for the buffers' contents");
  tensors[num_tensors] = (at_tensor_t){(uint64_t)ptr, (uint64_t)n * (uint64_t)elem_size,
                                       elem_size, n, role, 0, 0, resident};
  return num_tensors++;
}

void attacc_set_phase(int phase) { compute_phase = phase == 1; }

/* With on, attacc_finalize writes each channel's commands instance by instance, an "ITEM
 * <channel> <program id>" line before each, for a harness that schedules several instances of a
 * channel as AttAcc's generator does. Kept across attacc_init. */
void attacc_set_streams(int on) { streams = on != 0; }

static const char *op_name(char op) {
  switch (op) {
  case 'M': return "PIM_MAC_AB";
  case 'G': return "PIM_WR_GB";
  case 'V': return "PIM_MV_GB";
  case 'S': return "PIM_MV_SB";
  default: return "PIM_BARRIER";
  }
}

/* The channels take turns command by command between barriers, and every channel gets each
 * barrier, as AttAcc's generators write them. */
void attacc_finalize(void) {
  if (!trace_fp)
    return;
  close_instance();
  cur_pid = -1;
  if (streams) {
    uint64_t commands = 0;
    for (int c = 0; c < AT_CHANNELS; c++)
      for (size_t i = 0; i < chan_list[c].n; i++) {
        const at_cmd_t *x = &chan_list[c].v[i];
        if (x->op == 'I') {
          fprintf(trace_fp, "ITEM %d %d\n", c, x->row);
          continue;
        }
        fprintf(trace_fp, "%s 0x%08" PRIx64 "\n", op_name(x->op),
                address(c, x->fv, x->op == 'M' ? x->row : 0, x->op == 'M' ? x->col : 0));
        commands += x->op != 'B';
      }
    fclose(trace_fp);
    trace_fp = NULL;
    fprintf(stderr, "[attacc-runtime] AttAcc streams: commands %" PRIu64 ", instances %" PRIu64
                    ", lanes disagree %" PRIu64 ", off map %" PRIu64 ", lane off %" PRIu64
                    ", overflow %" PRIu64 ", buffer reads %" PRIu64 "\n",
            commands, stats.instances, stats.lane_mismatch, stats.off_map, stats.lane_off,
            stats.overflow, stats.buffer_reads);
    return;
  }
  size_t at[AT_CHANNELS] = {0};
  uint64_t commands = 0;
  int busy = 0;
  for (int c = 0; c < AT_CHANNELS; c++)
    busy += chan_list[c].n > 0;
  for (;;) {
    int left = 0;
    for (int c = 0; c < AT_CHANNELS; c++)
      left |= at[c] < chan_list[c].n;
    if (!left)
      break;
    for (int going = 1; going;) {
      going = 0;
      for (int c = 0; c < AT_CHANNELS; c++) {
        while (at[c] < chan_list[c].n && chan_list[c].v[at[c]].op == 'I')
          at[c]++;
        if (at[c] >= chan_list[c].n || chan_list[c].v[at[c]].op == 'B')
          continue;
        const at_cmd_t *x = &chan_list[c].v[at[c]++];
        fprintf(trace_fp, "%s 0x%08" PRIx64 "\n", op_name(x->op),
                address(c, x->fv, x->op == 'M' ? x->row : 0, x->op == 'M' ? x->col : 0));
        commands++;
        going = 1;
      }
    }
    int barrier = 0;
    for (int c = 0; c < AT_CHANNELS; c++)
      if (at[c] < chan_list[c].n && chan_list[c].v[at[c]].op == 'B') {
        barrier = 1;
        at[c]++;
      }
    if (barrier) {
      stats.barriers++;
      for (int c = 0; c < AT_CHANNELS; c++)
        fprintf(trace_fp, "PIM_BARRIER 0x%08" PRIx64 "\n", (uint64_t)c << SHIFT_CH);
    }
  }
  fclose(trace_fp);
  trace_fp = NULL;
  fprintf(stderr, "[attacc-runtime] AttAcc: commands %" PRIu64 ", barriers %" PRIu64
                  ", busy channels %d, instances %" PRIu64 ", lanes disagree %" PRIu64
                  ", off map %" PRIu64 ", lane off %" PRIu64 ", overflow %" PRIu64
                  ", buffer reads %" PRIu64 ", accumulator loads %" PRIu64 ", other writes %" PRIu64
                  ", other devices' accesses %" PRIu64 "\n",
          commands, stats.barriers, busy, stats.instances, stats.lane_mismatch, stats.off_map,
          stats.lane_off, stats.overflow, stats.buffer_reads, stats.accumulator_loads,
          stats.other_writes, stats.other_devices);
}
