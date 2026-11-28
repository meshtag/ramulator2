/* HBM-PIM B: DCC's HBM3-PIM machine (third_party/DCC/src/Ramulator2/HBMPIM, HBM3-PIM.cpp)
 * under our HBM3_PIM device's command set (HBM3_PIM.cpp, OptiPIM's device). DCC's organization
 * HBM3_8Gb_2R adds a rank (stack ID) level: 2 pseudochannels x 2 ranks x 4 bank groups x 4
 * banks, 64 banks a channel, 16384 rows a bank. DCC's HBM3_5.2Gbps timings are carried over in
 * absolute time: their clock is 1e6/(rate/4) = 769 ps with nBL 2, ours 1e6/(rate/2) = 384 ps
 * with nBL 4, so every cycle count doubles. As in DCC's device, activate spacing (nRRDS), the
 * four-activate window and column-to-column spacing across bank groups (nCCDS) hold per rank,
 * the data bus (nBL) per pseudochannel. */
#include "dram/dram.h"
#include "dram/lambdas.h"

namespace Ramulator {

class HBM3_PIM_B : public IDRAM, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IDRAM, HBM3_PIM_B, "HBM3_PIM_B",
                                    "HBM3_PIM_B Device Model")

public:
  inline static const std::map<std::string, Organization> org_presets = {
      //   name        density   DQ    Ch Pch  Ra  Bg Ba  Sa       Ro       Co
      {"HBM3_8Gb_2R", {8 << 10, 128, {1, 2, 2, 4, 4, 1 << 5, 1 << 9, 1 << 6}}},
  };

  inline static const std::map<std::string, std::vector<int>> timing_presets = {
      //   name       rate   nBL  nCL  nRCDRD  nRCDWR  nRP  nRAS  nRC  nWR nRTPS
      //   nRTPL  nCWL  nCCDS  nCCDL  nRRDS  nRRDL  nWTRS  nWTRL  nRTW  nFAW
      //   nRFC  nRFCSB  nREFI  nREFISB  nRREFD  tCK_ps
      {"HBM3_5.2Gbps", {5200, 4, 38, 38, 38, 38, 90, 126, 42, 12,
                        16,   12, 4, 8, 4, 8, 16, 22, 6, 78,
                        -1,   520, 10140, -1, 22, 384}},
  };

  /************************************************
   *                Organization
   ***********************************************/
  const int m_internal_prefetch_size = 2;

  inline static constexpr ImplDef m_levels = {
      "channel",  "pseudochannel", "rank", "bankgroup", "bank",
      "subarray", "row",           "column",
  };

  /************************************************
   *             Requests & Commands
   ***********************************************/
  inline static constexpr ImplDef m_commands = {
      "ACT",   "PRE",   "PREA",  "RD",    "WR",    "RDA",   "WRA",
      "REFab", "REFsb", "RFMab", "RFMsb", "SASEL", "BKRD",  "BKWR",
  };

  inline static const ImplLUT m_command_scopes = LUT(m_commands, m_levels,
                                                     {
                                                         {"ACT", "row"},
                                                         {"PRE", "subarray"},
                                                         {"PREA", "channel"},
                                                         {"RD", "column"},
                                                         {"WR", "column"},
                                                         {"RDA", "column"},
                                                         {"WRA", "column"},
                                                         {"REFab", "channel"},
                                                         {"REFsb", "bank"},
                                                         {"RFMab", "channel"},
                                                         {"RFMsb", "bank"},
                                                         {"SASEL", "row"},
                                                         {"BKRD", "column"},
                                                         {"BKWR", "column"},
                                                     });

  inline static const ImplLUT m_command_meta =
      LUT<DRAMCommandMeta>(m_commands, {// open?   close?   access?  refresh?
                                        {"ACT", {true, false, false, false}},
                                        {"PRE", {false, true, false, false}},
                                        {"PREA", {false, true, false, false}},
                                        {"RD", {false, false, true, false}},
                                        {"WR", {false, false, true, false}},
                                        {"RDA", {false, true, true, false}},
                                        {"WRA", {false, true, true, false}},
                                        {"REFab", {false, false, false, true}},
                                        {"REFsb", {false, false, false, true}},
                                        {"RFMab", {false, false, false, true}},
                                        {"RFMsb", {false, false, false, true}},
                                        {"SASEL", {false, false, false, false}},
                                        {"BKRD", {false, false, true, false}},
                                        {"BKWR", {false, false, true, false}}});

  inline static constexpr ImplDef m_requests = {
      "read",          "write",          "all-bank-refresh",
      "bank-read",     "bank-write",     "per-bank-refresh",
      "all-bank-rfm",  "per-bank-rfm",
  };

  inline static const ImplLUT m_request_translations =
      LUT(m_requests, m_commands,
          {{"read", "RD"},
           {"write", "WR"},
           {"all-bank-refresh", "REFab"},
           {"per-bank-refresh", "REFsb"},
           {"all-bank-rfm", "RFMab"},
           {"per-bank-rfm", "RFMsb"},
           {"bank-read", "BKRD"},
           {"bank-write", "BKWR"}});

  /************************************************
   *                   Timing
   ***********************************************/
  inline static constexpr ImplDef m_timings = {
      "rate",   "nBL",   "nCL",     "nRCDRD", "nRCDWR", "nRP",   "nRAS",
      "nRC",    "nWR",   "nRTPS",   "nRTPL",  "nCWL",   "nCCDS", "nCCDL",
      "nRRDS",  "nRRDL", "nWTRS",   "nWTRL",  "nRTW",   "nFAW",  "nRFC",
      "nRFCSB", "nREFI", "nREFISB", "nRREFD", "tCK_ps"};

  /************************************************
   *                 Node States
   ***********************************************/
  inline static constexpr ImplDef m_states = {"Opened", "Closed", "Selected",
                                              "N/A", "Refreshing"};

  inline static const ImplLUT m_init_states = LUT(m_levels, m_states,
                                                  {
                                                      {"channel", "N/A"},
                                                      {"pseudochannel", "N/A"},
                                                      {"rank", "N/A"},
                                                      {"bankgroup", "N/A"},
                                                      {"bank", "Closed"},
                                                      {"subarray", "Closed"},
                                                      {"row", "Closed"},
                                                      {"column", "N/A"},
                                                  });

public:
  struct Node : public DRAMNodeBase<HBM3_PIM_B> {
    Node(HBM3_PIM_B *dram, Node *parent, int level, int id)
        : DRAMNodeBase<HBM3_PIM_B>(dram, parent, level, id) {};
  };
  std::vector<Node *> m_channels;

  // Lambdas::Action::Channel::PREab and Lambdas::Preq::Channel::RequireAllBanksClosed walk at
  // most three levels below the channel. Under the rank level the banks sit four below, so
  // these walk pseudochannel, rank, bank group and bank, with the generic helpers' logic, so
  // a refresh here behaves as on HBM3_PIM.
  static void PREab_ranked(Node *node, int cmd, int target_id, Clk_t clk) {
    for (auto pc : node->m_child_nodes)
      for (auto ra : pc->m_child_nodes)
        for (auto bg : ra->m_child_nodes)
          for (auto bank : bg->m_child_nodes) {
            bank->m_state = m_states["Closed"];
            bank->m_row_state.clear();
          }
  }

  static int RequireAllBanksClosed_ranked(Node *node, int cmd, const AddrVec_t &addr_vec,
                                          Clk_t clk) {
    for (auto pc : node->m_child_nodes)
      for (auto ra : pc->m_child_nodes)
        for (auto bg : ra->m_child_nodes)
          for (auto bank : bg->m_child_nodes)
            if (bank->m_state != m_states["Closed"])
              return m_commands["PREA"];
    return cmd;
  }

  FuncMatrix<ActionFunc_t<Node>> m_actions;
  FuncMatrix<PreqFunc_t<Node>> m_preqs;
  FuncMatrix<RowhitFunc_t<Node>> m_rowhits;
  FuncMatrix<RowopenFunc_t<Node>> m_rowopens;

public:
  void tick() override { m_clk++; };

  void init() override {
    RAMULATOR_DECLARE_SPECS();
    set_organization();
    set_timing_vals();

    set_actions();
    set_preqs();
    set_rowhits();
    set_rowopens();

    create_nodes();
  };

  void issue_command(int command, const AddrVec_t &addr_vec) override {
    int channel_id = addr_vec[m_levels["channel"]];
    m_channels[channel_id]->update_timing(command, addr_vec, m_clk);
    m_channels[channel_id]->update_states(command, addr_vec, m_clk);
  };

  int get_preq_command(int command, const AddrVec_t &addr_vec) override {
    int channel_id = addr_vec[m_levels["channel"]];
    return m_channels[channel_id]->get_preq_command(command, addr_vec, m_clk);
  };

  bool check_ready(int command, const AddrVec_t &addr_vec) override {
    int channel_id = addr_vec[m_levels["channel"]];
    return m_channels[channel_id]->check_ready(command, addr_vec, m_clk);
  };

  bool check_rowbuffer_hit(int command, const AddrVec_t &addr_vec) override {
    int channel_id = addr_vec[m_levels["channel"]];
    return m_channels[channel_id]->check_rowbuffer_hit(command, addr_vec,
                                                       m_clk);
  };

  bool check_node_open(int command, const AddrVec_t &addr_vec) override {
    int channel_id = addr_vec[m_levels["channel"]];
    return m_channels[channel_id]->check_node_open(command, addr_vec, m_clk);
  };

private:
  void set_organization() {
    m_channel_width =
        param_group("org").param<int>("channel_width").default_val(64);

    m_organization.count.resize(m_levels.size(), -1);

    if (auto preset_name =
            param_group("org").param<std::string>("preset").optional()) {
      if (org_presets.count(*preset_name) > 0) {
        m_organization = org_presets.at(*preset_name);
      } else {
        throw ConfigurationError(
            "Unrecognized organization preset \"{}\" in {}!", *preset_name,
            get_name());
      }
    }

    if (auto dq = param_group("org").param<int>("dq").optional()) {
      m_organization.dq = *dq;
    }

    for (int i = 0; i < m_levels.size(); i++) {
      auto level_name = m_levels(i);
      if (auto sz = param_group("org").param<int>(level_name).optional()) {
        m_organization.count[i] = *sz;
      }
    }

    if (auto density = param_group("org").param<int>("density").optional()) {
      m_organization.density = *density;
    }

    size_t _density = size_t(m_organization.count[m_levels["pseudochannel"]]) *
                      size_t(m_organization.count[m_levels["rank"]]) *
                      size_t(m_organization.count[m_levels["bankgroup"]]) *
                      size_t(m_organization.count[m_levels["bank"]]) *
                      size_t(m_organization.count[m_levels["subarray"]]) *
                      size_t(m_organization.count[m_levels["row"]]) *
                      size_t(m_organization.count[m_levels["column"]]) *
                      size_t(m_organization.dq);
    _density >>= 20;
    if (m_organization.density != _density) {
      throw ConfigurationError("Calculated {} channel density {} Mb does not "
                               "equal the provided density {} Mb!",
                               get_name(), _density, m_organization.density);
    }
  };

  void set_timing_vals() {
    m_timing_vals.resize(m_timings.size(), -1);

    bool preset_provided = false;
    if (auto preset_name =
            param_group("timing").param<std::string>("preset").optional()) {
      if (timing_presets.count(*preset_name) > 0) {
        m_timing_vals = timing_presets.at(*preset_name);
        preset_provided = true;
      } else {
        throw ConfigurationError("Unrecognized timing preset \"{}\" in {}!",
                                 *preset_name, get_name());
      }
    }

    if (auto dq = param_group("timing").param<int>("rate").optional()) {
      if (preset_provided) {
        throw ConfigurationError(
            "Cannot change the transfer rate of {} when using a speed preset!",
            get_name());
      }
      m_timing_vals("rate") = *dq;
    }
    int tCK_ps = 1E6 / (m_timing_vals("rate") / 2);
    m_timing_vals("tCK_ps") = tCK_ps;

    constexpr int tRFC_TABLE[1][4] = {
        {160, 260, 350, 450},
    };

    int density_id = [](int density_Mb) -> int {
      switch (density_Mb) {
      case 2048:
        return 0;
      case 4096:
        return 1;
      case 8192:
        return 2;
      case 16384:
        return 3;
      default:
        return -1;
      }
    }(m_organization.density);

    m_timing_vals("nRFC") = JEDEC_rounding(tRFC_TABLE[0][density_id], tCK_ps);
    m_timing_vals("nREFISB") =
        JEDEC_rounding(tRFC_TABLE[0][density_id], tCK_ps);

    for (int i = 1; i < m_timings.size() - 1; i++) {
      auto timing_name = std::string(m_timings(i));
      if (auto provided_timing =
              param_group("timing").param<int>(timing_name).optional()) {
        m_timing_vals(i) = *provided_timing;
      } else if (auto provided_timing =
                     param_group("timing")
                         .param<float>(timing_name.replace(0, 1, "t"))
                         .optional()) {
        m_timing_vals(i) = JEDEC_rounding(*provided_timing, tCK_ps);
      }
    }

    for (int i = 0; i < m_timing_vals.size(); i++) {
      if (m_timing_vals(i) == -1) {
        throw ConfigurationError("In \"{}\", timing {} is not specified!",
                                 get_name(), m_timings(i));
      }
    }

    m_read_latency = m_timing_vals("nCL") + m_timing_vals("nBL");

#define V(timing) (m_timing_vals(timing))
    populate_timingcons(
        this, {
                  /*** Channel ***/
                  {.level = "channel",
                   .preceding = {"ACT"},
                   .following = {"ACT", "PRE", "PREA", "REFab", "REFsb",
                                 "RFMab", "RFMsb"},
                   .latency = 2},

                  /*** Rank (stack ID): activates, as in DCC's device ***/
                  {.level = "rank",
                   .preceding = {"ACT"},
                   .following = {"ACT"},
                   .latency = V("nRRDS")},
                  {.level = "rank",
                   .preceding = {"ACT"},
                   .following = {"ACT"},
                   .latency = V("nFAW"),
                   .window = 4},

                  /*** Pseudo Channel ***/
                  {.level = "pseudochannel",
                   .preceding = {"ACT"},
                   .following = {"REFsb", "RFMsb"},
                   .latency = V("nRRDS") + 1},
                  {.level = "pseudochannel",
                   .preceding = {"REFsb", "RFMsb"},
                   .following = {"REFsb", "RFMsb"},
                   .latency = V("nRREFD")},
                  {.level = "pseudochannel",
                   .preceding = {"REFsb", "RFMsb"},
                   .following = {"ACT"},
                   .latency = V("nRREFD") - 1},
                  {.level = "pseudochannel",
                   .preceding = {"RD", "RDA"},
                   .following = {"RD", "RDA"},
                   .latency = V("nBL")},
                  {.level = "pseudochannel",
                   .preceding = {"WR", "WRA"},
                   .following = {"WR", "WRA"},
                   .latency = V("nBL")},
                  // Column to column across bank groups holds per rank, as in DCC's
                  // device. The bus (nBL above) stays per pseudochannel.
                  {.level = "rank",
                   .preceding = {"RD", "RDA"},
                   .following = {"RD", "RDA"},
                   .latency = V("nCCDS")},
                  {.level = "rank",
                   .preceding = {"WR", "WRA"},
                   .following = {"WR", "WRA"},
                   .latency = V("nCCDS")},
                  {.level = "pseudochannel",
                   .preceding = {"RD", "RDA"},
                   .following = {"WR", "WRA"},
                   .latency = V("nCL") + V("nBL") + 2 - V("nCWL")},
                  {.level = "pseudochannel",
                   .preceding = {"WR", "WRA"},
                   .following = {"RD", "RDA"},
                   .latency = V("nCWL") + V("nBL") + V("nWTRS")},
                  {.level = "pseudochannel",
                   .preceding = {"RD"},
                   .following = {"PREA"},
                   .latency = V("nRTPS")},
                  {.level = "pseudochannel",
                   .preceding = {"WR"},
                   .following = {"PREA"},
                   .latency = V("nCWL") + V("nBL") + V("nWR")},
                  {.level = "pseudochannel",
                   .preceding = {"ACT"},
                   .following = {"PREA"},
                   .latency = V("nRAS")},
                  {.level = "pseudochannel",
                   .preceding = {"PREA"},
                   .following = {"ACT"},
                   .latency = V("nRP")},
                  {.level = "pseudochannel",
                   .preceding = {"ACT"},
                   .following = {"REFab", "RFMab"},
                   .latency = V("nRC")},
                  {.level = "pseudochannel",
                   .preceding = {"PRE", "PREA"},
                   .following = {"REFab", "RFMab"},
                   .latency = V("nRP")},
                  {.level = "pseudochannel",
                   .preceding = {"RDA"},
                   .following = {"REFab", "RFMab"},
                   .latency = V("nRP") + V("nRTPS")},
                  {.level = "pseudochannel",
                   .preceding = {"WRA"},
                   .following = {"REFab", "RFMab"},
                   .latency = V("nCWL") + V("nBL") + V("nWR") + V("nRP")},
                  {.level = "pseudochannel",
                   .preceding = {"REFab", "RFMab"},
                   .following = {"ACT", "REFsb", "RFMsb"},
                   .latency = V("nRFC")},

                  /*** Same Bank Group ***/
                  {.level = "bankgroup",
                   .preceding = {"RD", "RDA"},
                   .following = {"RD", "RDA"},
                   .latency = V("nCCDL")},
                  {.level = "bankgroup",
                   .preceding = {"WR", "WRA"},
                   .following = {"WR", "WRA"},
                   .latency = V("nCCDL")},
                  {.level = "bankgroup",
                   .preceding = {"WR", "WRA"},
                   .following = {"RD", "RDA"},
                   .latency = V("nCWL") + V("nBL") + V("nWTRL")},
                  {.level = "bankgroup",
                   .preceding = {"ACT"},
                   .following = {"ACT"},
                   .latency = V("nRRDL")},
                  {.level = "bankgroup",
                   .preceding = {"ACT"},
                   .following = {"REFsb", "RFMsb"},
                   .latency = V("nRRDL") + 1},
                  {.level = "bankgroup",
                   .preceding = {"REFsb", "RFMsb"},
                   .following = {"ACT"},
                   .latency = V("nRRDL") - 1},

                  /*** Bank ***/
                  // No bank-level ACT to ACT, ACT to PRE or PRE to ACT, as in OptiPIM,
                  // because of subarray-level parallelism. The subarray level holds them.
                  {.level = "bank",
                   .preceding = {"ACT"},
                   .following = {"RD", "RDA", "BKRD"},
                   .latency = V("nRCDRD")},
                  {.level = "bank",
                   .preceding = {"ACT"},
                   .following = {"WR", "WRA", "BKWR"},
                   .latency = V("nRCDWR")},
                  {.level = "bank",
                   .preceding = {"RD", "BKRD"},
                   .following = {"PRE"},
                   .latency = V("nRTPL")},
                  {.level = "bank",
                   .preceding = {"WR", "BKWR"},
                   .following = {"PRE"},
                   .latency = V("nCWL") + V("nBL") + V("nWR")},
                  {.level = "bank",
                   .preceding = {"RDA"},
                   .following = {"ACT", "REFsb", "RFMsb"},
                   .latency = V("nRTPL") + V("nRP")},
                  {.level = "bank",
                   .preceding = {"WRA"},
                   .following = {"ACT", "REFsb", "RFMsb"},
                   .latency = V("nCWL") + V("nBL") + V("nWR") + V("nRP")},
                  {.level = "bank",
                   .preceding = {"RD"},
                   .following = {"PRE"},
                   .latency = V("nRTPS")},

                  /*** Subarray ***/
                  {.level = "subarray",
                   .preceding = {"ACT"},
                   .following = {"ACT"},
                   .latency = V("nRC")},
                  {.level = "subarray",
                   .preceding = {"ACT"},
                   .following = {"PRE", "SASEL"},
                   .latency = V("nRAS")},
                  {.level = "subarray",
                   .preceding = {"PRE"},
                   .following = {"ACT"},
                   .latency = V("nRP")},
                  // OptiPIM's sibling latencies from Ramulator-SALP, nRA = nCL/2 and
                  // nWA = nCWL + nBL + nWR/2, from this preset's timings.
                  {.level = "subarray",
                   .preceding = {"RD", "RDA"},
                   .following = {"SASEL", "ACT", "RD", "RDA"},
                   .latency = V("nCL") / 2,
                   .is_sibling = true},
                  {.level = "subarray",
                   .preceding = {"WR", "WRA"},
                   .following = {"SASEL", "ACT", "WR", "WRA"},
                   .latency = V("nCWL") + V("nBL") + V("nWR") / 2,
                   .is_sibling = true},
              });
#undef V
  };

  void set_actions() {
    m_actions.resize(m_levels.size(),
                     std::vector<ActionFunc_t<Node>>(m_commands.size()));

    m_actions[m_levels["channel"]][m_commands["PREA"]] = PREab_ranked;

    m_actions[m_levels["subarray"]][m_commands["ACT"]] =
        Lambdas::Action::Subarray::ACT<HBM3_PIM_B>;
    m_actions[m_levels["subarray"]][m_commands["PRE"]] =
        Lambdas::Action::Subarray::PRE<HBM3_PIM_B>;
    m_actions[m_levels["subarray"]][m_commands["SASEL"]] =
        Lambdas::Action::Subarray::SASEL<HBM3_PIM_B>;
    m_actions[m_levels["subarray"]][m_commands["RDA"]] =
        Lambdas::Action::Subarray::PRE<HBM3_PIM_B>;
    m_actions[m_levels["subarray"]][m_commands["WRA"]] =
        Lambdas::Action::Subarray::PRE<HBM3_PIM_B>;
  };

  void set_preqs() {
    m_preqs.resize(m_levels.size(),
                   std::vector<PreqFunc_t<Node>>(m_commands.size()));

    m_preqs[m_levels["channel"]][m_commands["REFab"]] = RequireAllBanksClosed_ranked;
    m_preqs[m_levels["bank"]][m_commands["REFsb"]] =
        Lambdas::Preq::Bank::RequireBankClosed<HBM3_PIM_B>;

    m_preqs[m_levels["subarray"]][m_commands["RD"]] =
        Lambdas::Preq::Subarray::RequireRowSelected<HBM3_PIM_B>;
    m_preqs[m_levels["subarray"]][m_commands["WR"]] =
        Lambdas::Preq::Subarray::RequireRowSelected<HBM3_PIM_B>;
    m_preqs[m_levels["subarray"]][m_commands["BKRD"]] =
        Lambdas::Preq::Subarray::RequireRowSelected<HBM3_PIM_B>;
    m_preqs[m_levels["subarray"]][m_commands["BKWR"]] =
        Lambdas::Preq::Subarray::RequireRowSelected<HBM3_PIM_B>;
  };

  void set_rowhits() {
    m_rowhits.resize(m_levels.size(),
                     std::vector<RowhitFunc_t<Node>>(m_commands.size()));

    m_rowhits[m_levels["subarray"]][m_commands["RD"]] =
        Lambdas::RowHit::Subarray::RDWR<HBM3_PIM_B>;
    m_rowhits[m_levels["subarray"]][m_commands["WR"]] =
        Lambdas::RowHit::Subarray::RDWR<HBM3_PIM_B>;
    m_rowhits[m_levels["subarray"]][m_commands["BKRD"]] =
        Lambdas::RowHit::Subarray::RDWR<HBM3_PIM_B>;
    m_rowhits[m_levels["subarray"]][m_commands["BKWR"]] =
        Lambdas::RowHit::Subarray::RDWR<HBM3_PIM_B>;
  }

  void set_rowopens() {
    m_rowopens.resize(m_levels.size(),
                      std::vector<RowopenFunc_t<Node>>(m_commands.size()));

    m_rowopens[m_levels["subarray"]][m_commands["RD"]] =
        Lambdas::RowOpen::Subarray::RDWR<HBM3_PIM_B>;
    m_rowopens[m_levels["subarray"]][m_commands["WR"]] =
        Lambdas::RowOpen::Subarray::RDWR<HBM3_PIM_B>;
    m_rowopens[m_levels["subarray"]][m_commands["BKRD"]] =
        Lambdas::RowOpen::Subarray::RDWR<HBM3_PIM_B>;
    m_rowopens[m_levels["subarray"]][m_commands["BKWR"]] =
        Lambdas::RowOpen::Subarray::RDWR<HBM3_PIM_B>;
  }

  void create_nodes() {
    int num_channels = m_organization.count[m_levels["channel"]];
    for (int i = 0; i < num_channels; i++) {
      Node *channel = new Node(this, nullptr, 0, i);
      m_channels.push_back(channel);
    }
  };
};

} // namespace Ramulator
