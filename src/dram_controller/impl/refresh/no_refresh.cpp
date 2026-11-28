#include "base/base.h"
#include "dram_controller/controller.h"
#include "dram_controller/refresh.h"

namespace Ramulator {

/* No refresh. HBM-PIM A's device has no rank level, so AllBank, which sends a refresh per
 * rank, sends none there. HBM3_PIM_B has a rank level, and this keeps it at A's model, refresh
 * off, until the PIM controller's refresh path is modelled for both. */
class NoRefresh : public IRefreshManager, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IRefreshManager, NoRefresh, "None", "No refresh.")
  public:
    void init() override {};
    void setup(IFrontEnd* frontend, IMemorySystem* memory_system) override {};
    void tick() override {};
};

}       // namespace Ramulator
